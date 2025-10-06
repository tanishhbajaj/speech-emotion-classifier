# Frontend - Speech-to-Text → Emotion Classifier

React TypeScript frontend for the Speech-to-Text → Emotion Classifier application.

## Features

- **Audio Recording**: Web Audio API with MediaRecorder for high-quality audio capture
- **Real-time Processing**: Live transcription and emotion classification
- **Responsive Design**: Mobile-first design with accessibility features
- **Error Handling**: Comprehensive error handling with user-friendly messages
- **Modern UI**: Clean, intuitive interface with visual feedback

## Technology Stack

- **React 18** with TypeScript
- **Web Audio API** for audio recording
- **Axios** for API communication
- **React Hot Toast** for notifications
- **Lucide React** for icons
- **CSS3** with modern features (Grid, Flexbox, Custom Properties)

## Development

### Prerequisites

- Node.js 18+
- npm or yarn

### Setup

```bash
# Install dependencies
npm install

# Start development server
npm start
```

The app will be available at `http://localhost:3000`.

### Available Scripts

- `npm start` - Start development server
- `npm run build` - Build for production
- `npm test` - Run tests
- `npm run lint` - Run ESLint
- `npm run lint:fix` - Fix ESLint issues
- `npm run type-check` - Run TypeScript type checking

## Architecture

### Components

- **App.tsx** - Main application component
- **Recorder.tsx** - Audio recording component
- **ResultCard.tsx** - Results display component

### API Client

- **client.ts** - Axios-based API client with error handling
- Type-safe API functions
- Request/response interceptors
- Utility functions for data formatting

### Styling

- **App.css** - Global styles and layout
- **Component CSS** - Scoped component styles
- CSS Custom Properties for theming
- Responsive design with mobile-first approach

## Audio Recording

The app uses the Web Audio API with the following features:

- **High-quality recording** with noise suppression and echo cancellation
- **Real-time visual feedback** with waveform animation
- **Format support** for WebM, WAV, and other formats
- **Error handling** for microphone permissions and device issues

## Accessibility

- **Keyboard navigation** support
- **Screen reader** compatibility with ARIA labels
- **High contrast** design
- **Focus management** for interactive elements

## Browser Support

- Chrome 60+
- Firefox 55+
- Safari 11+
- Edge 79+

## Environment Variables

```env
REACT_APP_API_URL=http://localhost:8000
```

## Deployment

### Docker

```bash
# Build production image
docker build -t speech-emotion-frontend .

# Run container
docker run -p 3000:3000 speech-emotion-frontend
```

### Static Hosting

```bash
# Build for production
npm run build

# Deploy build/ directory to your hosting provider
```

## Performance

- **Code splitting** with React.lazy
- **Asset optimization** with build process
- **Gzip compression** in production
- **Caching strategies** for static assets

## Testing

```bash
# Run tests
npm test

# Run tests with coverage
npm test -- --coverage

# Run tests in watch mode
npm test -- --watch
```

## Contributing

1. Follow TypeScript strict mode
2. Use functional components with hooks
3. Follow ESLint rules
4. Write tests for new components
5. Ensure accessibility compliance
