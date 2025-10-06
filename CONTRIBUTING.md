# Contributing to Speech-to-Text → Text Emotion Classifier

## Development Setup

1. Fork the repository
2. Clone your fork: `git clone https://github.com/your-username/speech-emotion-classifier.git`
3. Set up development environment:
   ```bash
   make setup
   make up
   ```

## Code Style

### Python (Backend)
- Follow PEP 8
- Use type hints for all function signatures
- Maximum line length: 88 characters (Black formatter)
- Use `ruff` for linting and `black` for formatting

```bash
# Format code
cd backend && black . && ruff check --fix .
```

### TypeScript (Frontend)
- Use strict TypeScript mode
- Follow ESLint rules
- Use functional components with hooks
- Maximum line length: 100 characters

```bash
# Format code
cd frontend && npm run lint:fix
```

## Commit Conventions

Use conventional commits format:

```
type(scope): description

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes
- `refactor`: Code refactoring
- `test`: Adding tests
- `chore`: Maintenance tasks

Examples:
```
feat(api): add batch emotion classification endpoint
fix(frontend): handle audio recording errors gracefully
docs(readme): update deployment instructions
```

## Testing

### Backend Tests
```bash
cd backend
pytest tests/ -v
```

### Frontend Tests
```bash
cd frontend
npm test
```

### Integration Tests
```bash
make test
```

## Pull Request Process

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Add tests for new functionality
4. Ensure all tests pass: `make test`
5. Update documentation if needed
6. Submit a pull request with a clear description

## Model Development

### Training New Models
1. Update `backend/train.py` with your changes
2. Document hyperparameters and results
3. Include evaluation metrics
4. Update model export process if needed

### Adding New Emotion Labels
1. Update the emotion labels in `backend/app/models/emotion_model.py`
2. Retrain the model with new labels
3. Update frontend emotion display components
4. Update API documentation

## Security Guidelines

- Never commit API keys or secrets
- Use environment variables for configuration
- Validate all user inputs
- Follow OWASP guidelines for web security

## Performance Guidelines

- Profile code changes that affect inference speed
- Use appropriate data types (float16 vs float32)
- Implement caching where appropriate
- Monitor memory usage

## Documentation

- Update README.md for user-facing changes
- Add docstrings to new functions
- Update API documentation for endpoint changes
- Include examples in documentation

## Questions?

Open an issue or contact the maintainers for questions about contributing.
