#!/bin/bash

# Download training datasets for emotion classification
set -e

echo "Downloading training datasets..."

# Create data directory
mkdir -p data

# Download GoEmotions dataset (will be downloaded automatically by Hugging Face)
echo "GoEmotions dataset will be downloaded automatically during training"

# Download sample audio files for testing
echo "Downloading sample audio files..."

# Create test audio directory
mkdir -p data/test_audio

# Download sample audio files (you can replace these with your own test files)
echo "Creating sample test audio files..."

# Create a simple test audio file using text-to-speech (if available)
if command -v espeak &> /dev/null; then
    echo "Creating test audio files with espeak..."
    
    # Create test sentences for different emotions
    espeak -w data/test_audio/happy.wav "I am so happy and excited today!"
    espeak -w data/test_audio/sad.wav "I feel really sad and lonely right now"
    espeak -w data/test_audio/angry.wav "This is absolutely ridiculous and I am furious"
    espeak -w data/test_audio/fear.wav "I am really worried and scared about this situation"
    espeak -w data/test_audio/neutral.wav "The weather is nice today and everything is fine"
    
    echo "Test audio files created successfully"
else
    echo "espeak not available. Creating placeholder audio files..."
    
    # Create empty placeholder files
    touch data/test_audio/happy.wav
    touch data/test_audio/sad.wav
    touch data/test_audio/angry.wav
    touch data/test_audio/fear.wav
    touch data/test_audio/neutral.wav
    
    echo "Placeholder audio files created. Replace with actual audio files for testing."
fi

# Download pre-trained models (optional)
echo "Downloading pre-trained models..."

# Create models directory
mkdir -p models

# Download DistilRoBERTa model (will be downloaded automatically by transformers)
echo "Pre-trained models will be downloaded automatically during training"

# Download Whisper model (will be downloaded automatically by whisper)
echo "Whisper model will be downloaded automatically during first use"

echo "Data download completed!"
echo ""
echo "Next steps:"
echo "1. Run 'python train.py' to train the emotion classifier"
echo "2. Run 'python export_model.py' to export the trained model"
echo "3. Start the API server with 'uvicorn app.main:app --reload'"
