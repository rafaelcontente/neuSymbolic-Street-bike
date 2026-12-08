// moto_sim.cpp - C++ simulation engine for the street bike.
// Physics (roll/steer balance), PD controller, symbolic safety shield,
// event-camera (DVS) generator, and lateral perturbations.
// Outputs trajectory.json consumed by the web dashboard (Three.js).
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <cstdlib>
#include <ctime>

struct Frame {
    double t, x, roll, roll_rate, steer, steer_rate, v;
    double action_proposed, action_applied;
    bool shield_intervened;
    int spikes;
    std::vector<std::array<int,3>> events;
};

int main() {
    std::srand(42);

    const double g = 9.81, h = 0.6;
    const double c = 1.0;
    const double dt = 0.02;
    const int N = 600;
    const double target_v = 5.0;
    const double Kp = 12.0, Kd = 4.0, Kpv = 3.0;
    const double shield_thresh = 0.45, max_roll = 0.8, max_steer = 0.5;
    const double thr_roll = 0.02, thr_steer = 0.02, thr_v = 0.2;
    const int W = 50, H = 50;

    double roll = 0.0, roll_rate = 0.0, steer = 0.0, steer_rate = 0.0;
    double v = target_v, x = 0.0;
    double prev_roll = 0, prev_steer = 0, prev_v = target_v;

    std::vector<Frame> frames;
    frames.reserve(N);

    for (int i = 0; i < N; ++i) {
        double t = i * dt;

        double pert = 0.0;
        if (std::rand() / (double)RAND_MAX < 0.04) {
            pert = (std::rand() / (double)RAND_MAX - 0.5) * 0.6;
        }

        double proposed = Kp * roll + Kd * roll_rate;
        proposed = std::max(-max_steer, std::min(max_steer, proposed));

        bool intervened = false;
        double applied = proposed;
        if (std::fabs(roll) > shield_thresh) {
            double emergency = 2.0 * (Kp * roll + Kd * roll_rate);
            emergency = std::max(-max_steer, std::min(max_steer, emergency));
            applied = emergency;
            intervened = true;
        }

        double drive = Kpv * (target_v - v);
        double roll_acc = (g / h) * roll - c * v * applied;
        roll_rate += (roll_acc + pert) * dt;
        roll += roll_rate * dt;
        steer_rate = (applied - steer) / 0.05;
        steer += steer_rate * dt;
        v += drive * dt;
        x += v * dt;

        std::vector<std::array<int,3>> events;
        double d_roll = roll - prev_roll;
        double d_steer = steer - prev_steer;
        double d_v = v - prev_v;
        int px = (int)((steer + max_steer) / (2 * max_steer) * (W - 1));
        int py = (int)((roll + max_roll) / (2 * max_roll) * (H - 1));
        px = std::max(0, std::min(W - 1, px));
        py = std::max(0, std::min(H - 1, py));
        if (std::fabs(d_roll) > thr_roll)
            events.push_back({px, py, d_roll > 0 ? 1 : -1});
        if (std::fabs(d_steer) > thr_steer)
            events.push_back({px, py, d_steer > 0 ? 1 : -1});
        if (std::fabs(d_v) > thr_v)
            events.push_back({px, py, d_v > 0 ? 1 : -1});

        int spikes = (int)(12.0 + 40.0 * std::fabs(roll) + 8.0 * std::fabs(roll_rate));
        if (intervened) spikes += 25;

        Frame f{t, x, roll, roll_rate, steer, steer_rate, v,
                proposed, applied, intervened, spikes, events};
        frames.push_back(f);

        prev_roll = roll; prev_steer = steer; prev_v = v;

        if (std::fabs(roll) > max_roll) {
            roll = 0; roll_rate = 0; steer = 0; steer_rate = 0;
        }
    }

    // Write JSON - robust, no trailing commas
    std::ofstream out("trajectory.json");
    out << "{\n  \"dt\": " << dt << ",\n  \"frames\": [\n";
    for (size_t i = 0; i < frames.size(); ++i) {
        const Frame& f = frames[i];
        out << "    {\"t\":" << f.t
            << ",\"x\":" << f.x
            << ",\"roll\":" << f.roll
            << ",\"roll_rate\":" << f.roll_rate
            << ",\"steer\":" << f.steer
            << ",\"steer_rate\":" << f.steer_rate
            << ",\"v\":" << f.v
            << ",\"proposed\":" << f.action_proposed
            << ",\"applied\":" << f.action_applied
            << ",\"shield\":" << (f.shield_intervened ? "true" : "false")
            << ",\"spikes\":" << f.spikes
            << ",\"events\":[";
        for (size_t e = 0; e < f.events.size(); ++e) {
            if (e > 0) out << ",";
            out << "[" << f.events[e][0] << "," << f.events[e][1] << "," << f.events[e][2] << "]";
        }
        out << "]}";
        if (i + 1 < frames.size()) out << ",";
        out << "\n";
    }
    out << "  ]\n}\n";
    out.close();

    std::cout << "Simulation complete. Wrote " << frames.size()
              << " frames to trajectory.json\n";
    return 0;
}
