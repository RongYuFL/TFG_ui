#!/bin/bash
set -e

# Activate environment if using conda (optional)
# source activate degstalk || true

# Change to workspace directory
cd /workspace

# Execute command passed to container
exec "$@"
