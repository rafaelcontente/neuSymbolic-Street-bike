#!/bin/bash
PORT=8080
URL="http://localhost:${PORT}/web_dashboard/index.html"

echo "🚀 NeuroMoto – a iniciar..."

# 1. Matar qualquer servidor anterior na mesma porta
PID=$(lsof -ti :${PORT} 2>/dev/null)
if [ -n "$PID" ]; then
  echo "⚠️  Porta ${PORT} ocupada (PID: $PID) – a libertar..."
  kill -9 $PID 2>/dev/null
  sleep 0.5
fi

# 2. Iniciar novo servidor em background
python -m http.server ${PORT} > /dev/null 2>&1 &
SERVER_PID=$!
sleep 1

# 3. Verificar se arrancou
if ! kill -0 $SERVER_PID 2>/dev/null; then
  echo "❌ Erro: o servidor não arrancou."
  exit 1
fi

# 4. Abrir browser
echo "🌐 A abrir ${URL}..."
open "${URL}"

echo "✅ Servidor a correr (PID: $SERVER_PID)"
echo "⏹  Para parar manualmente: kill ${SERVER_PID}"
echo "   Ou fecha este terminal com Ctrl+C"

# 5. Manter o script vivo até Ctrl+C
trap "echo '⏹ A parar servidor...'; kill $SERVER_PID 2>/dev/null; exit 0" INT TERM
wait $SERVER_PID
