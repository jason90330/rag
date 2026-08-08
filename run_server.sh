#!/bin/bash
# Script to launch the MCP REST server using py310 python environment

PYTHON_ENV="/home/jason/anaconda3/envs/py310/bin/python"

# Ensure Qdrant is running
if ! docker ps | grep -q qdrant; then
    echo "Starting Qdrant Docker container..."
    docker run -d --name qdrant -p 6333:6333 qdrant/qdrant || docker start pedantic_visvesvaraya || docker start qdrant
fi

echo "Starting MCP & REST API Server on port 8005..."
$PYTHON_ENV mcp_server.py
