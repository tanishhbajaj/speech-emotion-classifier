#!/usr/bin/env python3
"""
Simple test to verify the backend is working
"""
import requests
import time

def test_backend():
    """Test if backend is running"""
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"Backend is running: {data}")
            return True
        else:
            print(f"Backend returned status: {response.status_code}")
            return False
    except Exception as e:
        print(f"Backend not accessible: {e}")
        return False

if __name__ == "__main__":
    print("Testing backend connection...")
    if test_backend():
        print("SUCCESS: Backend is running!")
    else:
        print("FAILED: Backend is not running")
