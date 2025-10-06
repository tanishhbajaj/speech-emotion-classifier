#!/usr/bin/env python3
"""
Integration test for the Speech-to-Text → Emotion Classifier system
"""
import asyncio
import tempfile
import wave
import numpy as np
import requests
import time
from pathlib import Path


def create_test_audio(text: str, duration: float = 3.0, sample_rate: int = 22050) -> bytes:
    """Create a simple test audio file with sine wave"""
    # Generate a simple sine wave
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    frequency = 440  # A4 note
    audio_data = np.sin(frequency * 2 * np.pi * t) * 0.3
    
    # Convert to 16-bit PCM
    audio_data = (audio_data * 32767).astype(np.int16)
    
    # Create WAV file in memory
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
        with wave.open(temp_file.name, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_data.tobytes())
        
        # Read the file back as bytes
        with open(temp_file.name, 'rb') as f:
            audio_bytes = f.read()
        
        # Clean up
        Path(temp_file.name).unlink()
    
    return audio_bytes


def test_api_health(base_url: str = "http://localhost:8000") -> bool:
    """Test API health endpoint"""
    try:
        response = requests.get(f"{base_url}/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"Health check passed: {data}")
            return True
        else:
            print(f"Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"Health check error: {e}")
        return False


def test_emotion_classification(base_url: str = "http://localhost:8000") -> bool:
    """Test emotion classification endpoint"""
    try:
        test_texts = [
            "I am so happy today!",
            "I feel really sad and lonely",
            "This makes me absolutely furious!",
            "I'm worried about this situation",
            "Wow, that's surprising!",
            "That's disgusting",
            "The weather is nice today"
        ]
        
        for text in test_texts:
            response = requests.post(
                f"{base_url}/api/v1/emotion",
                json={"text": text},
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"Emotion classification for '{text}': {data['emotion']} ({data['confidence']:.3f})")
            else:
                print(f"Emotion classification failed for '{text}': {response.status_code}")
                return False
        
        return True
        
    except Exception as e:
        print(f"Emotion classification error: {e}")
        return False


def test_audio_transcription(base_url: str = "http://localhost:8000") -> bool:
    """Test audio transcription endpoint"""
    try:
        # Create test audio
        audio_data = create_test_audio("Hello world", duration=2.0)
        
        # Test transcription
        files = {"audio": ("test.wav", audio_data, "audio/wav")}
        response = requests.post(
            f"{base_url}/api/v1/transcribe",
            files=files,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"Audio transcription: '{data['text']}' (duration: {data['duration']:.1f}s)")
            return True
        else:
            print(f"Audio transcription failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"Audio transcription error: {e}")
        return False


def test_combined_endpoint(base_url: str = "http://localhost:8000") -> bool:
    """Test combined transcription and emotion classification"""
    try:
        # Create test audio
        audio_data = create_test_audio("I am feeling great today", duration=3.0)
        
        # Test combined endpoint
        files = {"audio": ("test.wav", audio_data, "audio/wav")}
        response = requests.post(
            f"{base_url}/api/v1/transcribe-and-emotion",
            files=files,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"Combined processing:")
            print(f"   Text: '{data['text']}'")
            print(f"   Emotion: {data['emotion']} ({data['confidence']:.3f})")
            print(f"   Duration: {data['duration']:.1f}s")
            return True
        else:
            print(f"Combined processing failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"Combined processing error: {e}")
        return False


def test_models_info(base_url: str = "http://localhost:8000") -> bool:
    """Test models info endpoint"""
    try:
        response = requests.get(f"{base_url}/api/v1/models/info", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print(f"Models info:")
            print(f"   STT Provider: {data['stt']['provider']}")
            print(f"   Emotion Model: {data['emotion']['model_name']}")
            print(f"   Available Emotions: {', '.join(data['available_emotions'])}")
            return True
        else:
            print(f"Models info failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"Models info error: {e}")
        return False


def main():
    """Run all integration tests"""
    print("Starting Speech-to-Text -> Emotion Classifier Integration Tests")
    print("=" * 70)
    
    base_url = "http://localhost:8000"
    
    # Wait for API to be ready
    print("Waiting for API to be ready...")
    for i in range(30):  # Wait up to 30 seconds
        if test_api_health(base_url):
            break
        time.sleep(1)
        print(f"   Attempt {i+1}/30...")
    else:
        print("API not ready after 30 seconds. Please start the backend server.")
        return False
    
    print("\nRunning Integration Tests")
    print("-" * 40)
    
    tests = [
        ("Health Check", test_api_health),
        ("Models Info", test_models_info),
        ("Emotion Classification", test_emotion_classification),
        ("Audio Transcription", test_audio_transcription),
        ("Combined Processing", test_combined_endpoint),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\nTesting: {test_name}")
        try:
            if test_func(base_url):
                passed += 1
                print(f"PASSED: {test_name}")
            else:
                print(f"FAILED: {test_name}")
        except Exception as e:
            print(f"ERROR: {test_name} - {e}")
    
    print("\n" + "=" * 70)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("All tests passed! The system is working correctly.")
        return True
    else:
        print("Some tests failed. Please check the logs above.")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
