import React, { useState } from 'react';
import { Toaster } from 'react-hot-toast';
import { Mic, RotateCcw } from 'lucide-react';
import Recorder from './components/Recorder';
import ResultCard from './components/ResultCard';
import { EmotionResult } from './api/client';
import './App.css';

const App: React.FC = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<EmotionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRecordingStart = () => {
    setIsRecording(true);
    setError(null);
    setResult(null);
  };

  const handleRecordingStop = () => {
    setIsRecording(false);
  };

  const handleProcessingStart = () => {
    setIsProcessing(true);
    setError(null);
  };

  const handleProcessingComplete = (emotionResult: EmotionResult) => {
    setResult(emotionResult);
    setIsProcessing(false);
  };

  const handleError = (errorMessage: string) => {
    setError(errorMessage);
    setIsRecording(false);
    setIsProcessing(false);
  };

  const handleReset = () => {
    setResult(null);
    setError(null);
    setIsRecording(false);
    setIsProcessing(false);
  };


  return (
    <div className="app">
      <Toaster 
        position="top-right"
        toastOptions={{
          duration: 4000,
          style: {
            background: '#363636',
            color: '#fff',
          },
        }}
      />
      
      <header className="app-header">
        <div className="container">
          <h1 className="app-title">
            <Mic className="title-icon" />
            Speech-to-Text → Emotion Classifier
          </h1>
          <p className="app-subtitle">
            Speak into your microphone and get real-time emotion analysis from your words
          </p>
        </div>
      </header>

      <main className="app-main">
        <div className="container">
          <div className="app-content">
            {/* Recording Section */}
            <section className="recording-section">
              <div className="card">
                <div className="card-header">
                  <h2>Speech-to-Text Emotion Analysis</h2>
                  <p>Click the microphone to start listening - I'll transcribe and analyze your emotions</p>
                </div>
                
                <div className="recording-controls">
                  <Recorder
                    onRecordingStart={handleRecordingStart}
                    onRecordingStop={handleRecordingStop}
                    onProcessingStart={handleProcessingStart}
                    onProcessingComplete={handleProcessingComplete}
                    onError={handleError}
                    disabled={isProcessing}
                  />
                </div>

                {/* Status Indicators */}
                <div className="status-indicators">
                  {isRecording && (
                    <div className="status-item recording">
                      <Mic className="status-icon" />
                      <span>Recording...</span>
                    </div>
                  )}
                  
                  {isProcessing && (
                    <div className="status-item processing">
                      <RotateCcw className="status-icon spinning" />
                      <span>Analyzing emotion...</span>
                    </div>
                  )}
                </div>
              </div>
            </section>

            {/* Results Section */}
            {(result || error) && (
              <section className="results-section">
                <div className="card">
                  <div className="card-header">
                    <h2>Analysis Results</h2>
                    <button 
                      className="reset-button"
                      onClick={handleReset}
                      aria-label="Reset and start over"
                    >
                      <RotateCcw className="reset-icon" />
                      Reset
                    </button>
                  </div>
                  
                  {error && (
                    <div className="error-message">
                      <div className="error-content">
                        <h3>Error</h3>
                        <p>{error}</p>
                        <button 
                          className="retry-button"
                          onClick={handleReset}
                        >
                          Try Again
                        </button>
                      </div>
                    </div>
                  )}
                  
                  {result && <ResultCard result={result} />}
                </div>
              </section>
            )}


            {/* Instructions Section */}
            {!result && !error && (
              <section className="instructions-section">
                <div className="card">
                  <div className="card-header">
                    <h2>How to Use</h2>
                  </div>
                  
                  <div className="instructions">
                    <div className="instruction-step">
                      <div className="step-number">1</div>
                      <div className="step-content">
                        <h3>Click the Microphone</h3>
                        <p>Click the microphone button to start listening to your voice</p>
                      </div>
                    </div>
                    
                    <div className="instruction-step">
                      <div className="step-number">2</div>
                      <div className="step-content">
                        <h3>Speak Clearly</h3>
                        <p>Speak clearly for 3-10 seconds - I'll transcribe your words in real-time</p>
                      </div>
                    </div>
                    
                    <div className="instruction-step">
                      <div className="step-number">3</div>
                      <div className="step-content">
                        <h3>Get Emotion Analysis</h3>
                        <p>See the emotion classification of your spoken words with confidence scores</p>
                      </div>
                    </div>
                  </div>
                  
                  <div className="example-sentences">
                    <h3>Example Sentences to Speak</h3>
                    <div className="examples">
                      <div className="example-item">
                        <span className="example-text">"I am so happy today!"</span>
                        <span className="example-emotion">😊 Joy</span>
                      </div>
                      <div className="example-item">
                        <span className="example-text">"I feel really sad and lonely"</span>
                        <span className="example-emotion">😢 Sadness</span>
                      </div>
                      <div className="example-item">
                        <span className="example-text">"This makes me absolutely furious!"</span>
                        <span className="example-emotion">😠 Anger</span>
                      </div>
                      <div className="example-item">
                        <span className="example-text">"I'm worried about this situation"</span>
                        <span className="example-emotion">😨 Fear</span>
                      </div>
                    </div>
                  </div>
                </div>
              </section>
            )}
          </div>
        </div>
      </main>

      <footer className="app-footer">
        <div className="container">
          <p>
            Speech-to-Text → Emotion Classifier • 
            Built with React & FastAPI • 
            Powered by Web Speech API & DistilRoBERTa
          </p>
        </div>
      </footer>
    </div>
  );
};

export default App;
