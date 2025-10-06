.PHONY: help build up down test train export download-data clean logs

# Default target
help:
	@echo "Available commands:"
	@echo "  build         - Build Docker images"
	@echo "  up           - Start all services"
	@echo "  down         - Stop all services"
	@echo "  test         - Run all tests"
	@echo "  train        - Train emotion classifier model"
	@echo "  export       - Export trained model for production"
	@echo "  download-data - Download training datasets"
	@echo "  clean        - Clean up containers and volumes"
	@echo "  logs         - View service logs"

# Docker commands
build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

logs:
	docker-compose logs -f

clean:
	docker-compose down -v --remove-orphans
	docker system prune -f

# Development commands
test:
	@echo "Running backend tests..."
	cd backend && python -m pytest
	@echo "Running frontend tests..."
	cd frontend && npm test -- --watchAll=false

# ML commands
download-data:
	@echo "Downloading training datasets..."
	cd backend && bash scripts/download_data.sh

train:
	@echo "Training emotion classifier..."
	cd backend && python train.py

export:
	@echo "Exporting model for production..."
	cd backend && python export_model.py

# Quick setup for new developers
setup: download-data train export
	@echo "Setup complete! Run 'make up' to start the application."

# Integration testing
integration-test:
	@echo "Running integration tests..."
	python test_integration.py

# Production deployment
deploy-prod:
	docker-compose -f docker-compose.prod.yml up -d

# Development with hot reload
dev:
	docker-compose -f docker-compose.dev.yml up
