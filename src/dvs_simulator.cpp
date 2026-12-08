#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <cmath>

namespace py = pybind11;

struct Event {
    int x;
    int y;
    double timestamp;
    int polarity;
};

class DVSSimulator {
private:
    int width;
    int height;
    double threshold;
    std::vector<double> previous_frame;
    double current_time;
    
public:
    DVSSimulator(int w, int h, double thresh) 
        : width(w), height(h), threshold(thresh), current_time(0.0) {
        previous_frame.resize(w * h, 0.0);
    }
    
    std::vector<Event> generate_events(double roll, double steer, double velocity) {
        std::vector<Event> events;
        
        int roll_pixel = static_cast<int>((roll + 1.0) * 0.5 * height);
        int steer_pixel = static_cast<int>((steer + 1.0) * 0.5 * width);
        
        roll_pixel = std::max(0, std::min(height - 1, roll_pixel));
        steer_pixel = std::max(0, std::min(width - 1, steer_pixel));
        
        double intensity = std::abs(velocity) / 10.0;
        int idx = roll_pixel * width + steer_pixel;
        double prev_intensity = previous_frame[idx];
        double diff = intensity - prev_intensity;
        
        if (std::abs(diff) > threshold) {
            Event e;
            e.x = steer_pixel;
            e.y = roll_pixel;
            e.timestamp = current_time;
            e.polarity = (diff > 0) ? 1 : -1;
            events.push_back(e);
            previous_frame[idx] = intensity;
        }
        
        current_time += 0.005;
        return events;
    }
    
    void reset() {
        std::fill(previous_frame.begin(), previous_frame.end(), 0.0);
        current_time = 0.0;
    }
    
    int get_width() const { return width; }
    int get_height() const { return height; }
};

PYBIND11_MODULE(dvs_simulator, m) {
    m.doc() = "DVS Simulator in C++";
    
    py::class_<Event>(m, "Event")
        .def_readwrite("x", &Event::x)
        .def_readwrite("y", &Event::y)
        .def_readwrite("timestamp", &Event::timestamp)
        .def_readwrite("polarity", &Event::polarity);
    
    py::class_<DVSSimulator>(m, "DVSSimulator")
        .def(py::init<int, int, double>())
        .def("generate_events", &DVSSimulator::generate_events)
        .def("reset", &DVSSimulator::reset)
        .def("get_width", &DVSSimulator::get_width)
        .def("get_height", &DVSSimulator::get_height);
}
