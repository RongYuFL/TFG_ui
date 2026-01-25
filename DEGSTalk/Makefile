# DEGSTalk Docker Makefile
# Convenience commands for Docker operations

.PHONY: build up down shell logs clean help

# Build the Docker image
build:
	docker-compose build

# Start the container
up:
	docker-compose up -d

# Stop the container
down:
	docker-compose down

# Enter the container shell
shell:
	docker-compose exec degstalk bash

# View container logs
logs:
	docker-compose logs -f degstalk

# Clean up containers and volumes
clean:
	docker-compose down -v
	docker rmi degstalk:latest || true

# Build and start
rebuild: build up

# Run prepare script in container
prepare:
	docker-compose exec degstalk bash scripts/docker_prepare.sh

# Run training in container
train:
	@read -p "Enter dataset path (e.g., data/Obama): " dataset; \
	read -p "Enter output path (e.g., output/Obama): " output; \
	read -p "Enter GPU ID (default 0): " gpu; \
	gpu=$${gpu:-0}; \
	docker-compose exec degstalk bash scripts/train_xx.sh $$dataset $$output $$gpu

# Help
help:
	@echo "DEGSTalk Docker Commands:"
	@echo "  make build      - Build the Docker image"
	@echo "  make up         - Start the container"
	@echo "  make down       - Stop the container"
	@echo "  make shell      - Enter the container shell"
	@echo "  make logs       - View container logs"
	@echo "  make clean      - Clean up containers and images"
	@echo "  make rebuild    - Rebuild and start"
	@echo "  make prepare    - Run prepare script"
	@echo "  make train      - Run training (interactive)"
