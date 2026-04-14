# Multi-Flavor Model Logging System

A production-ready **interactive dashboard** that trains scikit-learn and PyTorch models, logs them under different MLflow model flavors, compares their performance, and runs live predictions — all without touching the terminal.

---

## ✨ Features

### 🚀 Full-Stack ML Workflow
- **Train on demand** with live hyperparameter adjustment via sliders
- **Watch progress streams** in real-time using Server-Sent Events (SSE)
- **Multiple model flavors** — sklearn (Random Forest) & PyTorch (MLP) in a single experiment
- **Compare metrics** side-by-side with interactive charts (bar, radar, loss curves)
- **Live inference** — adjust 13 wine features and get instant predictions
- **MLflow integration** — automatically logs models, metrics, and metadata
- **Explore flavors** — inspect raw MLmodel YAML configurations

### 🎨 Modern UI/UX
- **Dark theme** with beautiful gradients and animations
- **Fully responsive** — works perfectly on mobile, tablet, desktop
- **Real-time updates** — live progress bars, loss curves, status messages
- **Accessibility-first** — semantic HTML, ARIA labels, keyboard navigation
- **Toast notifications** — success/error feedback without interruption

### 📊 Advanced Analytics
- **Confusion matrices** — visual classification results for both models
- **Metric comparison grid** — accuracy, F1 score, log loss side-by-side
- **Interactive charts** — Bar charts, radar charts, loss curves with Chart.js
- **Training analytics** — epoch-by-epoch loss tracking for PyTorch

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### 1. Clone & Install
```bash
# Clone the repository
git clone <repo-url>
cd mini_project_4_multi_flavor

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Dashboard
```bash
python app.py
```

### 3. Open in Browser
```
http://localhost:5000
```

**That's it!** The dashboard is now ready. No terminal commands needed after startup.

---

## 🎯 How It Works

### Step 1: Configure & Train
- Adjust hyperparameters using **interactive sliders**:
  - **sklearn**: `n_estimators` (10-300), `max_depth` (0-20, unlimited)
  - **PyTorch**: `epochs` (10-200), `learning_rate` (0.0001-0.01), hidden layers (16-256)
- Click **⚡ Train Both Models** to start training
- Watch **live progress bars** and **training metrics** stream in real-time

### Step 2: Logged to MLflow
- Both models automatically stored in the `multi_flavor_experiment`
- Each run gets a unique ID, metrics, and parameters
- Models saved with proper MLflow model signatures
- **Copy run IDs** with one click for tracking

### Step 3: Compare Performance
- **Metric comparison cards** show accuracy, F1 score, and log loss
- **Bar chart & radar chart** toggle for visual comparison
- **PyTorch loss curve** displays training dynamics
- **Confusion matrices** for both models visualize classification results

### Step 4: Live Inference
- **13 interactive wine feature sliders** (alcohol, acidity, color, etc.)
- Run both models simultaneously with predictions
- See **confidence distributions** for each predicted class
- Winner highlighted with **green glow** effect

### Step 5: MLflow Flavor Explorer
- Browse all **MLflow model flavors** available
- Click trained models (sklearn, pytorch) to inspect **raw YAML**
- Reference table of all flavors with API methods
- Learn `log_model()` and `load_model()` patterns

---

## 📁 Project Structure

```
mini_project_4_multi_flavor/
├── app.py                      # Flask backend + SSE + REST API
├── model_utils.py              # Training, evaluation, plotting helpers
├── multi_flavor_logging.ipynb   # Jupyter notebook documentation
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── verify.py                   # Basic verification script
├── templates/
│   └── index.html              # Single-page application (SPA)
├── static/
│   ├── style.css               # Dark theme design system
│   ├── app.js                  # Frontend state machine + Chart.js
│   └── (images, fonts auto-imported)
└── mlruns/                     # Local MLflow tracking store (auto-created)
    └── 1/
        └── models/             # Trained models with artifacts
            ├── m-{id}/         # sklearn model directory
            ├── m-{id}/         # pytorch model directory
            └── ...
```

---

## 🧠 Models & Flavors

| Framework | Algorithm | MLflow Flavor | Save Format | Input |
|-----------|-----------|---|---|---|
| **scikit-learn** | Random Forest | `mlflow.sklearn` | pickle + conda.yaml | Numerical (13 features) |
| **PyTorch** | MLP (2 hidden layers) | `mlflow.pytorch` | torch state_dict + metadata | Tensor (batch x 13) |

### Dataset: Wine Quality
- **Source**: sklearn.datasets.load_wine
- **Samples**: 178
- **Features**: 13 numerical (alcohol, acidity, phenols, etc.)
- **Classes**: 3 (cultivars: Class 0, 1, 2)
- **Split**: 80% train / 20% test (stratified)
- **Preprocessing**: StandardScaler normalization

---

## 🔄 API Endpoints

### Training
```
POST /api/train
Content-Type: application/json
{
  "n_estimators": 100,
  "max_depth": 10,
  "epochs": 50,
  "learning_rate": 0.001,
  "hidden_layer_1": 64,
  "hidden_layer_2": 32
}
```

### Predictions
```
POST /api/predict
Content-Type: application/json
{
  "features": [12.37, 0.94, 2.36, ...]  // 13 features
}
```

### MLflow Runs
```
GET /api/runs                   # Get all runs
GET /api/run/<run_id>          # Get specific run
GET /api/yaml/<run_id>         # Get model YAML
```

### Server-Sent Events
```
GET /api/train/stream          # Stream training progress
```

---

## 🛠 Environment Variables (Optional)

Create a `.env` file in the project root:

```env
# Flask
FLASK_ENV=development
FLASK_DEBUG=True
FLASK_PORT=5000

# MLflow
MLFLOW_EXPERIMENT_NAME=multi_flavor_experiment
MLFLOW_TRACKING_URI=file:./mlruns

# Model
DEFAULT_TRAIN_TEST_SPLIT=0.2
RANDOM_STATE=42
```

---

## 📊 Performance Tips

### Faster Training
- Reduce `n_estimators` (start with 50)
- Reduce `epochs` (start with 20)
- Use fewer hidden layer neurons

### Better Models
- Increase `n_estimators` for sklearn (up to 200)
- Increase `epochs` for PyTorch (50-100)
- Experiment with learning rates (0.0001 - 0.01)
- Adjust hidden layer sizes for model capacity

### GPU Support (PyTorch)
```python
# Edit model_utils.py:
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Models will auto-use GPU if available
```

---

## 🧪 Testing & Verification

### Run verification script
```bash
python verify.py
```

This checks:
- Dataset loading ✓
- Model training ✓
- MLflow logging ✓
- Inference pipeline ✓

### View MLflow native UI (optional)
```bash
mlflow ui
# Opens: http://localhost:5001
```

---

## 📚 Documentation

### Jupyter Notebook
```bash
jupyter notebook multi_flavor_logging.ipynb
```
Includes step-by-step walkthroughs, code explanations, and advanced examples.

### Code Comments
Both `app.py` and `model_utils.py` include detailed docstrings and inline comments explaining:
- SSE streaming logic
- Training pipelines
- MLflow API usage
- Data preprocessing
- Chart generation

---

## 🐛 Troubleshooting

### Issue: "Address already in use" on port 5000
**Solution**: Change port in `app.py`:
```python
app.run(debug=True, host="0.0.0.0", port=5001)  # Change 5001 to any free port
```

### Issue: Models not appearing after training
**Solution**: Check Flask logs in terminal:
```bash
# Look for errors starting with "ERROR" or "Exception"
# Common issues: missing dependencies, GPU memory
```

### Issue: Inference predictions seem wrong
**Solution**: Ensure feature ranges are correct:
- Wine features are scaled (mean≈0, std≈1)
- Sliders auto-populate with min/max from data
- Try middle-range slider values first

### Issue: Chart doesn't update
**Solution**: Hard refresh browser:
- Windows/Linux: `Ctrl + Shift + R`
- macOS: `Cmd + Shift + R`

---

## 🔐 Security Notes

⚠️ **Development Only**: This is a demo project. For production:
- ✅ Add authentication/authorization
- ✅ Validate all inputs server-side
- ✅ Use HTTPS with certificates
- ✅ Add CORS restrictions
- ✅ Implement rate limiting
- ✅ Store sensitive data in secrets manager

---

## 📝 License

This project is educational and open-source. Use freely for learning and workshops.

---

## 🤝 Contributing

Found a bug or have suggestions? Feel free to open an issue or submit a pull request!

### Development Setup
```bash
git clone <repo>
cd mini_project_4_multi_flavor
pip install -r requirements.txt
python app.py
```

---

## 📞 Support

For issues or questions:
1. Check this README first
2. Run `python verify.py` for diagnostics
3. Check Flask terminal output for errors
4. Review code comments for implementation details

---

## 🎓 Learning Resources

- **MLflow Docs**: https://mlflow.org/docs/
- **scikit-learn**: https://scikit-learn.org/
- **PyTorch**: https://pytorch.org/
- **Server-Sent Events**: https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events
- **Chart.js**: https://www.chartjs.org/

---

**Happy training! 🚀**
