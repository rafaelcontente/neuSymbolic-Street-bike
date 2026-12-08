#!/bin/bash
echo "🚀 A iniciar servidor em http://localhost:8080..."
python3 -m http.server 8080 &
SERVER_PID=$!
sleep 1
echo "🌐 A abrir browser..."
open http://localhost:8080/web_dashboard/index.html
echo "✅ Servidor a correr (PID: $SERVER_PID)"
echo "⏹  Para parar: kill $SERVER_PID ou Ctrl+C"
wait $SERVER_PID
