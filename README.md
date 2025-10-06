# Speech-to-Text → Text Emotion Classifier

A production-ready web application that captures speech, transcribes it to text, and classifies the emotional content using machine learning.

## Architecture

```
┌─────────────────┐    HTTP/WebSocket    ┌─────────────────┐
│   React Frontend │ ◄─────────────────► │  FastAPI Backend │
│                 │                      │                 │
│ • Audio Capture │                      │ • STT Service   │
│ • UI/UX         │                      │ • Emotion ML    │
│ • Results Display│                     │ • API Endpoints │
└─────────────────┘                      └─────────────────┘
         │                                        │
         │                                        │
    Web Audio API                            ┌─────▼─────┐
    MediaRecorder                            │ Whisper STT│
                                            │ + RoBERTa  │
                                            │ Classifier │
                                            └────────────┘
```

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.9+ (for local development)
- Node.js 18+ (for local development)

### Local Development with Docker

```bash
# Clone and setup
git clone <repository-url>
cd speech-emotion-classifier

# Build and run everything
make up

# The app will be available at:
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Local Development (CPU)

```bash
# Backend setup
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Frontend setup (new terminal)
cd frontend
npm install
npm start
```

### Training Your Own Model

```bash
# Download dataset
make download-data

# Train model
make train

# Export for production
make export
```

## API Documentation

### Endpoints

#### 1. Transcribe Audio
```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -H "Content-Type: multipart/form-data" \
  -F "audio=@sample.wav"
```

**Response:**
```json
{
  "text": "I had a really long day today",
  "duration": 3.2,
  "confidence": 0.95
}
```

#### 2. Classify Emotion
```bash
curl -X POST "http://localhost:8000/api/v1/emotion" \
  -H "Content-Type: application/json" \
  -d '{"text": "I had a really long day today"}'
```

**Response:**
```json
{
  "emotion": "sadness",
  "scores": {
    "joy": 0.05,
    "sadness": 0.85,
    "anger": 0.03,
    "fear": 0.02,
    "surprise": 0.01,
    "disgust": 0.02,
    "neutral": 0.02
  }
}
```

#### 3. Transcribe and Classify (Combined)
```bash
curl -X POST "http://localhost:8000/api/v1/transcribe-and-emotion" \
  -H "Content-Type: multipart/form-data" \
  -F "audio=@sample.wav"
```

**Response:**
```json
{
  "text": "I had a really long day today",
  "duration": 3.2,
  "emotion": "sadness",
  "scores": {
    "joy": 0.05,
    "sadness": 0.85,
    "anger": 0.03,
    "fear": 0.02,
    "surprise": 0.01,
    "disgust": 0.02,
    "neutral": 0.02
  }
}
```

## Model Information

- **STT Model**: OpenAI Whisper (base model)
- **Emotion Classifier**: DistilRoBERTa fine-tuned on GoEmotions dataset
- **Emotion Labels**: `["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]`

## Testing

```bash
# Run all tests
make test

# Backend tests only
cd backend && pytest

# Frontend tests only
cd frontend && npm test

# Integration tests
python test_integration.py
```

## Deployment

### Docker Production
```bash
# Build production images
make build

# Run with production settings
docker-compose -f docker-compose.prod.yml up
```

### Cloud Deployment

#### Heroku
```bash
# Install Heroku CLI and login
heroku create your-app-name
heroku config:set MODEL_PATH=/app/models
git push heroku main
```

#### AWS ECS
```bash
# Build and push to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker build -t speech-emotion-classifier .
docker tag speech-emotion-classifier:latest <account>.dkr.ecr.us-east-1.amazonaws.com/speech-emotion-classifier:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/speech-emotion-classifier:latest
```

## Performance Notes

- **CPU Deployment**: Use quantized models or smaller Whisper variants
- **GPU Deployment**: Enable CUDA in Docker and use half-precision
- **Memory**: ~2GB RAM for base models, ~4GB for larger variants

## Troubleshooting

### Common Issues

1. **Audio not recording**: Check browser permissions and HTTPS requirements
2. **Model loading errors**: Ensure model files are downloaded and accessible
3. **CORS errors**: Verify frontend URL is in CORS_ALLOWED_ORIGINS

### Logs
```bash
# View backend logs
docker-compose logs backend

# View frontend logs
docker-compose logs frontend
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and code style.

## License

MIT License - see LICENSE file for details.
