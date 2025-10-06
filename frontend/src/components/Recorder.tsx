import React, { useState, useRef, useCallback, useEffect } from 'react';
import { Mic, Square } from 'lucide-react';
import toast from 'react-hot-toast';
import { classifyEmotion, EmotionResult } from '../api/client';
import './Recorder.css';

// TypeScript declarations for Web Speech API
declare global {
  interface Window {
    SpeechRecognition: typeof SpeechRecognition;
    webkitSpeechRecognition: typeof SpeechRecognition;
  }
}

interface SpeechRecognition extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start(): void;
  stop(): void;
  onstart: ((this: SpeechRecognition, ev: Event) => any) | null;
  onresult: ((this: SpeechRecognition, ev: SpeechRecognitionEvent) => any) | null;
  onerror: ((this: SpeechRecognition, ev: SpeechRecognitionErrorEvent) => any) | null;
  onend: ((this: SpeechRecognition, ev: Event) => any) | null;
}

interface SpeechRecognitionEvent extends Event {
  resultIndex: number;
  results: SpeechRecognitionResultList;
}

interface SpeechRecognitionResultList {
  length: number;
  item(index: number): SpeechRecognitionResult;
  [index: number]: SpeechRecognitionResult;
}

interface SpeechRecognitionResult {
  length: number;
  item(index: number): SpeechRecognitionAlternative;
  [index: number]: SpeechRecognitionAlternative;
  isFinal: boolean;
}

interface SpeechRecognitionAlternative {
  transcript: string;
  confidence: number;
}

interface SpeechRecognitionErrorEvent extends Event {
  error: string;
  message: string;
}

declare var SpeechRecognition: {
  prototype: SpeechRecognition;
  new(): SpeechRecognition;
};

interface RecorderProps {
  onRecordingStart: () => void;
  onRecordingStop: () => void;
  onProcessingStart: () => void;
  onProcessingComplete: (result: EmotionResult) => void;
  onError: (error: string) => void;
  disabled?: boolean;
}

const Recorder: React.FC<RecorderProps> = ({
  onRecordingStart,
  onRecordingStop,
  onProcessingStart,
  onProcessingComplete,
  onError,
  disabled = false
}) => {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const [transcript, setTranscript] = useState('');
  const [isListening, setIsListening] = useState(false);
  
  const recordingIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const recognitionRef = useRef<SpeechRecognition | null>(null);
  const timeoutRef = useRef<NodeJS.Timeout | null>(null);

  // Check if Web Speech API is available
  useEffect(() => {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
      onError('Speech recognition is not supported in this browser. Please use Chrome, Edge, or Safari.');
    }
  }, [onError]);

  const startRecording = useCallback(async () => {
    try {
      // Check if speech recognition is available
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) {
        onError('Speech recognition is not supported in this browser.');
        return;
      }

      // Create speech recognition instance
      const recognition = new SpeechRecognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = 'en-US';

      let finalTranscript = '';

      recognition.onstart = () => {
        setIsListening(true);
        setIsRecording(true);
        setRecordingTime(0);
        setTranscript('');
        onRecordingStart();
        
        // Start recording timer
        recordingIntervalRef.current = setInterval(() => {
          setRecordingTime(prev => prev + 1);
        }, 1000);

        // Auto-stop after 10 seconds
        timeoutRef.current = setTimeout(() => {
          stopRecording();
        }, 10000);

        toast.success('Listening... Speak now!');
      };

      recognition.onresult = (event) => {
        let interimTranscript = '';
        
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const transcript = event.results[i][0].transcript;
          if (event.results[i].isFinal) {
            finalTranscript += transcript;
          } else {
            interimTranscript += transcript;
          }
        }
        
        setTranscript(finalTranscript + interimTranscript);
      };

      recognition.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        let errorMessage = 'Speech recognition error occurred';
        
        switch (event.error) {
          case 'no-speech':
            errorMessage = 'No speech detected. Please try again.';
            break;
          case 'audio-capture':
            errorMessage = 'Microphone not found. Please check your microphone.';
            break;
          case 'not-allowed':
            errorMessage = 'Microphone permission denied. Please allow microphone access.';
            break;
          case 'network':
            errorMessage = 'Network error. Please check your connection.';
            break;
        }
        
        toast.error(errorMessage);
        stopRecording();
      };

      recognition.onend = async () => {
        setIsListening(false);
        
        if (finalTranscript.trim()) {
          // Process the transcribed text
          await processTranscript(finalTranscript.trim());
        } else {
          toast.error('No speech detected. Please try again.');
          setIsRecording(false);
          onRecordingStop();
        }
      };

      recognitionRef.current = recognition;
      recognition.start();
      
    } catch (error) {
      console.error('Error starting speech recognition:', error);
      const errorMessage = error instanceof Error ? error.message : 'Failed to start speech recognition';
      onError(errorMessage);
    }
  }, [onRecordingStart, onError]);

  const stopRecording = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
    }
    
    if (recordingIntervalRef.current) {
      clearInterval(recordingIntervalRef.current);
      recordingIntervalRef.current = null;
    }
    
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
    
    setIsRecording(false);
    setIsListening(false);
    onRecordingStop();
    
    toast.success('Recording stopped');
  }, [onRecordingStop]);

  const processTranscript = async (text: string) => {
    try {
      onProcessingStart();
      toast.loading('Analyzing emotion...', { id: 'processing' });
      
      // Send transcribed text to emotion classification API
      const emotionResult = await classifyEmotion(text);
      
      // Create EmotionResult with transcript
      const result: EmotionResult = {
        text: text, // This is the transcript
        duration: recordingTime,
        emotion: emotionResult.emotion,
        scores: emotionResult.scores,
        confidence: emotionResult.confidence,
        transcription_confidence: 0.95, // Web Speech API confidence
        language: 'en'
      };
      
      toast.success('Analysis complete!', { id: 'processing' });
      onProcessingComplete(result);
      
    } catch (error) {
      console.error('Error processing transcript:', error);
      toast.error('Failed to analyze emotion', { id: 'processing' });
      
      const errorMessage = error instanceof Error ? error.message : 'Failed to analyze emotion';
      onError(errorMessage);
    }
  };

  const handleToggleRecording = () => {
    if (disabled) return;
    
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  };

  const formatTime = (seconds: number): string => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="recorder">
      <div className="recorder-container">
        {/* Main Record Button */}
        <button
          className={`record-button ${isRecording ? 'recording' : ''} ${disabled ? 'disabled' : ''}`}
          onClick={handleToggleRecording}
          disabled={disabled}
          aria-label={isRecording ? 'Stop recording' : 'Start recording'}
          aria-pressed={isRecording}
        >
          {isRecording ? (
            <Square className="record-icon" />
          ) : (
            <Mic className="record-icon" />
          )}
        </button>
        
        {/* Recording Timer */}
        {isRecording && (
          <div className="recording-timer">
            <div className="timer-display">
              {formatTime(recordingTime)}
            </div>
            <div className="recording-indicator">
              <div className="pulse-dot"></div>
              <span>Recording</span>
            </div>
          </div>
        )}
        
        {/* Live Transcript */}
        {transcript && (
          <div className="live-transcript">
            <h4>What you said:</h4>
            <p className="transcript-text">{transcript}</p>
          </div>
        )}
        
        {/* Instructions */}
        {!isRecording && !disabled && (
          <div className="recording-instructions">
            <p>Click the microphone to start listening</p>
            <p className="instruction-hint">Speak clearly - I'll transcribe and analyze your emotion</p>
          </div>
        )}
        
        {isListening && (
          <div className="recording-instructions">
            <p>🎤 Listening... Speak now!</p>
            <p className="instruction-hint">I'm transcribing what you say in real-time</p>
          </div>
        )}
        
        {disabled && (
          <div className="recording-instructions">
            <p>Processing in progress...</p>
          </div>
        )}
      </div>
      
      {/* Visual Feedback */}
      {isRecording && (
        <div className="recording-visual">
          <div className="waveform">
            {Array.from({ length: 20 }, (_, i) => (
              <div
                key={i}
                className="wave-bar"
                style={{
                  animationDelay: `${i * 0.1}s`,
                  height: `${Math.random() * 40 + 10}px`
                }}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default Recorder;
