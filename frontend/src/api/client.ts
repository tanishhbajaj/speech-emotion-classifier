import axios, { AxiosResponse } from 'axios';

// API Configuration
const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

// Create axios instance
const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000, // 30 seconds timeout
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor for logging
apiClient.interceptors.request.use(
  (config) => {
    console.log(`API Request: ${config.method?.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => {
    console.error('API Request Error:', error);
    return Promise.reject(error);
  }
);

// Response interceptor for error handling
apiClient.interceptors.response.use(
  (response) => {
    console.log(`API Response: ${response.status} ${response.config.url}`);
    return response;
  },
  (error) => {
    console.error('API Response Error:', error);
    
    // Handle different error types
    if (error.response) {
      // Server responded with error status
      const { status, data } = error.response;
      
      switch (status) {
        case 400:
          throw new Error(data.message || 'Bad request. Please check your input.');
        case 413:
          throw new Error('File too large. Please use a smaller audio file.');
        case 422:
          throw new Error('Invalid input. Please check your data format.');
        case 429:
          throw new Error('Too many requests. Please wait a moment and try again.');
        case 500:
          throw new Error('Server error. Please try again later.');
        default:
          throw new Error(data.message || `Request failed with status ${status}`);
      }
    } else if (error.request) {
      // Network error
      throw new Error('Network error. Please check your connection and try again.');
    } else {
      // Other error
      throw new Error(error.message || 'An unexpected error occurred');
    }
  }
);

// Type definitions
export interface TranscriptionResult {
  text: string;
  duration: number;
  confidence?: number;
  language?: string;
}

export interface EmotionResult {
  text: string;
  duration: number;
  emotion: string;
  scores: Record<string, number>;
  confidence: number;
  transcription_confidence?: number;
  language?: string;
}

export interface EmotionClassificationResult {
  emotion: string;
  scores: Record<string, number>;
  confidence: number;
}

export interface BatchEmotionResult {
  results: EmotionClassificationResult[];
  processing_time: number;
}

export interface ModelsInfo {
  stt: {
    provider: string;
    model: string;
    device: string;
  };
  emotion: {
    model_name: string;
    device: string;
    num_labels: number;
    labels: string;
  };
  available_emotions: string[];
}

// API Functions

/**
 * Transcribe audio to text
 */
export const transcribeAudio = async (audioFile: File, language?: string): Promise<TranscriptionResult> => {
  const formData = new FormData();
  formData.append('audio', audioFile);
  
  if (language) {
    formData.append('language', language);
  }

  const response: AxiosResponse<TranscriptionResult> = await apiClient.post(
    '/api/v1/transcribe',
    formData,
    {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    }
  );

  return response.data;
};

/**
 * Classify emotion from text
 */
export const classifyEmotion = async (text: string): Promise<EmotionClassificationResult> => {
  const response: AxiosResponse<EmotionClassificationResult> = await apiClient.post(
    '/api/v1/emotion',
    { text }
  );

  return response.data;
};

/**
 * Transcribe audio and classify emotion in one request
 */
export const transcribeAndClassifyEmotion = async (
  audioFile: File, 
  language?: string
): Promise<EmotionResult> => {
  const formData = new FormData();
  formData.append('audio', audioFile);
  
  if (language) {
    formData.append('language', language);
  }

  const response: AxiosResponse<EmotionResult> = await apiClient.post(
    '/api/v1/transcribe-and-emotion',
    formData,
    {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    }
  );

  return response.data;
};

/**
 * Classify emotions for multiple texts in batch
 */
export const classifyEmotionBatch = async (texts: string[]): Promise<BatchEmotionResult> => {
  const response: AxiosResponse<BatchEmotionResult> = await apiClient.post(
    '/api/v1/emotion/batch',
    { texts }
  );

  return response.data;
};

/**
 * Get information about loaded models
 */
export const getModelsInfo = async (): Promise<ModelsInfo> => {
  const response: AxiosResponse<ModelsInfo> = await apiClient.get('/api/v1/models/info');
  return response.data;
};

/**
 * Health check
 */
export const healthCheck = async (): Promise<{ status: string; version: string }> => {
  const response = await apiClient.get('/health');
  return response.data;
};

// Utility functions

/**
 * Validate audio file
 */
export const validateAudioFile = (file: File): { valid: boolean; error?: string } => {
  // Check file type
  const allowedTypes = ['audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/webm', 'audio/ogg'];
  if (!allowedTypes.includes(file.type)) {
    return {
      valid: false,
      error: 'Invalid file type. Please use WAV, MP3, WebM, or OGG format.'
    };
  }

  // Check file size (10MB limit)
  const maxSize = 10 * 1024 * 1024; // 10MB
  if (file.size > maxSize) {
    return {
      valid: false,
      error: 'File too large. Please use a file smaller than 10MB.'
    };
  }

  return { valid: true };
};

/**
 * Format confidence score as percentage
 */
export const formatConfidence = (confidence: number): string => {
  return `${(confidence * 100).toFixed(1)}%`;
};

/**
 * Get emotion emoji
 */
export const getEmotionEmoji = (emotion: string): string => {
  const emojiMap: Record<string, string> = {
    joy: '😊',
    sadness: '😢',
    anger: '😠',
    fear: '😨',
    surprise: '😲',
    disgust: '🤢',
    neutral: '😐'
  };
  return emojiMap[emotion.toLowerCase()] || '❓';
};

/**
 * Get emotion color
 */
export const getEmotionColor = (emotion: string): string => {
  const colorMap: Record<string, string> = {
    joy: '#10b981',
    sadness: '#3b82f6',
    anger: '#ef4444',
    fear: '#f59e0b',
    surprise: '#8b5cf6',
    disgust: '#6b7280',
    neutral: '#6b7280'
  };
  return colorMap[emotion.toLowerCase()] || '#6b7280';
};

export default apiClient;
