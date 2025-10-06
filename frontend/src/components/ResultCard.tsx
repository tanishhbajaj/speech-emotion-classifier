import React from 'react';
import { Volume2, FileText, Brain, TrendingUp } from 'lucide-react';
import { EmotionResult } from '../api/client';
import './ResultCard.css';

interface ResultCardProps {
  result: EmotionResult;
}

const ResultCard: React.FC<ResultCardProps> = ({ result }) => {
  const getEmotionEmoji = (emotion: string): string => {
    const emojiMap: Record<string, string> = {
      joy: '😊',
      sadness: '😢',
      anger: '😠',
      fear: '😨',
      surprise: '😲',
      disgust: '🤢',
      neutral: '😐'
    };
    return emojiMap[emotion] || '❓';
  };

  const getEmotionColor = (emotion: string): string => {
    const colorMap: Record<string, string> = {
      joy: '#10b981',
      sadness: '#3b82f6',
      anger: '#ef4444',
      fear: '#f59e0b',
      surprise: '#8b5cf6',
      disgust: '#6b7280',
      neutral: '#6b7280'
    };
    return colorMap[emotion] || '#6b7280';
  };

  const formatConfidence = (confidence: number): string => {
    return `${(confidence * 100).toFixed(1)}%`;
  };

  const formatDuration = (duration: number): string => {
    return `${duration.toFixed(1)}s`;
  };

  // Sort emotions by score for display
  const sortedEmotions = Object.entries(result.scores)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 5); // Show top 5 emotions

  return (
    <div className="result-card">
      {/* Main Result */}
      <div className="result-main">
        <div className="result-header">
          <div className="result-icon">
            {getEmotionEmoji(result.emotion)}
          </div>
          <div className="result-info">
            <h3 className="result-emotion">
              {result.emotion.charAt(0).toUpperCase() + result.emotion.slice(1)}
            </h3>
            <p className="result-confidence">
              {formatConfidence(result.confidence)} confidence
            </p>
          </div>
        </div>
      </div>

      {/* Transcribed Text */}
      <div className="result-section">
        <div className="section-header">
          <FileText className="section-icon" />
          <h4>Transcribed Text</h4>
        </div>
        <div className="transcribed-text">
          <p>"{result.text}"</p>
          {result.duration && (
            <div className="audio-info">
              <Volume2 className="audio-icon" />
              <span>Duration: {formatDuration(result.duration)}</span>
              {result.transcription_confidence && (
                <span>• STT Confidence: {formatConfidence(result.transcription_confidence)}</span>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Emotion Scores */}
      <div className="result-section">
        <div className="section-header">
          <Brain className="section-icon" />
          <h4>Emotion Analysis</h4>
        </div>
        <div className="emotion-scores">
          {sortedEmotions.map(([emotion, score]) => (
            <div
              key={emotion}
              className={`emotion-item ${emotion === result.emotion ? 'predicted' : ''}`}
              style={{
                '--emotion-color': getEmotionColor(emotion)
              } as React.CSSProperties}
            >
              <div className="emotion-header">
                <span className="emotion-emoji">{getEmotionEmoji(emotion)}</span>
                <span className="emotion-label">
                  {emotion.charAt(0).toUpperCase() + emotion.slice(1)}
                </span>
                <span className="emotion-score">
                  {formatConfidence(score)}
                </span>
              </div>
              <div className="emotion-bar">
                <div
                  className="emotion-fill"
                  style={{
                    width: `${score * 100}%`,
                    backgroundColor: getEmotionColor(emotion)
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Processing Info */}
      <div className="result-section">
        <div className="section-header">
          <TrendingUp className="section-icon" />
          <h4>Processing Details</h4>
        </div>
        <div className="processing-info">
          <div className="info-item">
            <span className="info-label">Detected Language:</span>
            <span className="info-value">
              {result.language ? result.language.toUpperCase() : 'Auto-detected'}
            </span>
          </div>
          <div className="info-item">
            <span className="info-label">Model:</span>
            <span className="info-value">DistilRoBERTa + Whisper</span>
          </div>
          <div className="info-item">
            <span className="info-label">Processing:</span>
            <span className="info-value">Real-time</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ResultCard;
