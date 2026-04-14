"""
app.py
------
Flask backend for the Multi-Flavor Model Logging System.

Features:
  - Background training threads with real-time progress via Server-Sent Events (SSE)
  - MLflow integration for model versioning and experiment tracking
  - REST API for training, prediction, and model inspection
  - Shared state management with thread safety
  - Comprehensive error handling and logging

Author: MLOps Team
License: MIT
"""

import glob
import json
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Optional, Dict, Any, Tuple, List

import mlflow
import mlflow.sklearn as mlflow_sklearn
import mlflow.pytorch as mlflow_pytorch
import numpy as np
import torch
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from model_utils import MLP, load_and_split_data, train_pytorch, train_sklearn
from config import config

# ============================================================================
# Configuration & Logging
# ============================================================================

app = Flask(__name__)
app.config.update(
    FLASK_ENV=config.FLASK_ENV,
    DEBUG=config.FLASK_DEBUG,
    TESTING=config.FLASK_ENV == "testing",
    SEND_FILE_MAX_AGE_DEFAULT=0,
)

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)
logger.info(f"Starting Flask app in {config.FLASK_ENV} mode")

# ============================================================================
# Global State & Threading
# ============================================================================

# ============================================================================
# Global State & Threading
# ============================================================================

state: Dict[str, Any] = {
    "status":           "idle",   # idle | training | ready
    "sklearn_metrics":  None,
    "pytorch_metrics":  None,
    "sklearn_run_id":   None,
    "pytorch_run_id":   None,
    "sklearn_cm":       None,
    "pytorch_cm":       None,
    "sklearn_model":    None,
    "pytorch_model":    None,
    "data":             None,
    "params":           {},
    "error_message":    None,
}

state_lock = threading.Lock()
event_queue: queue.Queue = queue.Queue()

# MLflow configuration
mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = config.MLFLOW_EXPERIMENT_NAME
mlflow_client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
torch.device(config.get_torch_device())

logger.info(f"MLflow tracking URI: {config.MLFLOW_TRACKING_URI}")
logger.info(f"MLflow experiment: {EXPERIMENT_NAME}")


@app.after_request
def add_no_cache_headers(response):
    """Disable caching for static assets to make UI iterations visible immediately."""
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# ============================================================================
# Utility Functions
# ============================================================================

def push(event_type: str, payload: Optional[Dict] = None) -> None:
    """Push an event to the SSE queue.
    
    Args:
        event_type: Type of event (status, progress, complete, error, etc.)
        payload: Event data payload
    """
    if payload is None:
        payload = {}
    event_queue.put({"type": event_type, "data": payload})
    if event_type == "error":
        logger.error(f"Training error: {payload.get('message', 'Unknown error')}")


def validate_training_params(params: Dict) -> Tuple[bool, Optional[str]]:
    """Validate training parameters.
    
    Args:
        params: Dictionary of training parameters
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(params, dict):
        return False, "Parameters must be a dictionary"
    
    # Validate sklearn params
    n_estimators = params.get("n_estimators")
    if n_estimators is not None:
        try:
            n_est = int(n_estimators)
            if not (10 <= n_est <= 300):
                return False, "n_estimators must be between 10 and 300"
        except (ValueError, TypeError):
            return False, "n_estimators must be an integer"
    
    # Validate PyTorch params
    epochs = params.get("epochs")
    if epochs is not None:
        try:
            ep = int(epochs)
            if not (10 <= ep <= 200):
                return False, "epochs must be between 10 and 200"
        except (ValueError, TypeError):
            return False, "epochs must be an integer"
    
    lr = params.get("lr")
    if lr is not None:
        try:
            learning_rate = float(lr)
            if not (0.0001 <= learning_rate <= 0.01):
                return False, "learning_rate must be between 0.0001 and 0.01"
        except (ValueError, TypeError):
            return False, "learning_rate must be a number"
    
    return True, None


def _latest_mlmodel_for_flavor(flavor: str) -> Tuple[Optional[Path], Optional[str]]:
    """Find the newest MLmodel file that declares the requested flavor."""
    candidates = glob.glob("mlruns/**/MLmodel", recursive=True)
    ranked: List[Tuple[float, Path, str]] = []

    for candidate in candidates:
        p = Path(candidate)
        try:
            content = p.read_text(encoding="utf-8")
        except Exception:
            continue

        if flavor not in content.lower():
            continue

        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue

        ranked.append((mtime, p, content))

    if not ranked:
        return None, None

    ranked.sort(key=lambda item: item[0], reverse=True)
    _, latest_path, latest_content = ranked[0]
    return latest_path, latest_content


def _safe_read_text(path: Path) -> Optional[str]:
    """Best-effort file reader for artifact previews."""
    if not path.exists() or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


def _serialize_run(run: Any) -> Dict[str, Any]:
    """Convert an MLflow run object into a frontend-friendly payload."""
    metrics = run.data.metrics
    params = run.data.params

    return {
        "run_id": run.info.run_id,
        "status": run.info.status,
        "start_time": run.info.start_time,
        "end_time": run.info.end_time,
        "run_name": run.data.tags.get("mlflow.runName", "unnamed"),
        "flavor": params.get("flavor", "unknown"),
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "f1": metrics.get("f1_score"),
            "log_loss": metrics.get("log_loss"),
            "train_time": metrics.get("train_time"),
        },
        "params": params,
    }


def _run_score(run_payload: Dict[str, Any]) -> float:
    """Compute a comparable score for run-vs-run analysis."""
    metrics = run_payload.get("metrics", {})
    acc = float(metrics.get("accuracy") or 0.0)
    f1 = float(metrics.get("f1") or 0.0)
    log_loss = float(metrics.get("log_loss") or 999.0)
    train_time = float(metrics.get("train_time") or 999.0)

    loss_term = 1.0 / (1.0 + max(log_loss, 0.0))
    speed_term = 1.0 / (1.0 + max(train_time, 0.0))
    return round((acc * 0.45) + (f1 * 0.35) + (loss_term * 0.15) + (speed_term * 0.05), 6)


# ============================================================================
# SSE Streaming
# ============================================================================


@app.route("/api/train/stream")
def train_stream():
    """Server-Sent Events endpoint — streams training progress to the browser.
    
    Returns:
        Response: SSE stream with training events
    """
    def generate():
        """Generator function for SSE streaming."""
        timeout_counter = 0
        max_timeouts = 5  # Max consecutive timeouts before closing
        
        while True:
            try:
                event = event_queue.get(timeout=60)
                timeout_counter = 0  # Reset timeout counter on successful event
                yield f"data: {json.dumps(event)}\n\n"
                if event["type"] in ("complete", "error"):
                    break
            except queue.Empty:
                # Send periodic ping to keep connection alive
                timeout_counter += 1
                if timeout_counter >= max_timeouts:
                    logger.warning("SSE stream timeout - closing connection")
                    break
                yield f"data: {json.dumps({'type': 'ping'})}\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
        "Content-Type": "text/event-stream",
        "X-Accel-Buffering": "no",
    }
    
    try:
        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers=headers
        )
    except Exception as e:
        logger.error(f"SSE stream error: {str(e)}")
        return Response(
            f"data: {json.dumps({'type': 'error', 'data': {'message': 'Stream error'}})}\n\n",
            mimetype="text/event-stream",
            headers=headers,
            status=500,
        )


# ============================================================================
# Background Training Thread
# ============================================================================

def run_training(params: Dict[str, Any]) -> None:
    """Train both models in background thread with MLflow logging.
    
    Args:
        params: Dictionary of hyperparameters for both models
        
    Raises:
        Exception: Any exception during training is caught and logged
    """
    try:
        logger.info("Starting training run")
        mlflow.set_experiment(EXPERIMENT_NAME)

        # Flush stale events
        while not event_queue.empty():
            try:
                event_queue.get_nowait()
            except queue.Empty:
                break

        # Load data
        push("status", {"message": "Loading Wine dataset…", "step": "data"})
        logger.info("Loading dataset")
        data = load_and_split_data()
        
        with state_lock:
            state["data"] = data
            state["params"] = params
            state["error_message"] = None

        push("data_ready", {
            "feature_names": data["feature_names"],
            "class_names": data["class_names"],
            "feature_min": data["feature_min"],
            "feature_max": data["feature_max"],
            "feature_mean": data["feature_mean"],
        })

        # ================================================================
        # SKLEARN – Random Forest
        # ================================================================
        push("status", {"message": "Training Random Forest (sklearn flavor)…", "step": "sklearn"})
        logger.info("Training sklearn model")

        n_estimators = int(params.get("n_estimators", 100))
        max_depth_raw = params.get("max_depth", "")
        max_depth = int(max_depth_raw) if str(max_depth_raw).strip() not in ("", "0", "None") else None

        def sklearn_cb(ev: str, d: Dict) -> None:
            """Callback for sklearn training progress."""
            push(ev, d)

        try:
            with mlflow.start_run(run_name="sklearn_random_forest") as run:
                mlflow.log_params({
                    "n_estimators": n_estimators,
                    "max_depth": max_depth or "None",
                    "flavor": "mlflow.sklearn",
                })

                rf, rf_metrics, rf_cm, rf_preds = train_sklearn(
                    data, 
                    n_estimators=n_estimators, 
                    max_depth=max_depth, 
                    callback=sklearn_cb
                )

                mlflow.log_metrics({
                    "accuracy": rf_metrics["accuracy"],
                    "f1_score": rf_metrics["f1"],
                    "log_loss": rf_metrics["log_loss"],
                    "train_time": rf_metrics["train_time"],
                })

                sig = infer_signature(
                    data["X_test"], 
                    rf.predict(data["X_test"])
                )
                mlflow_sklearn.log_model(
                    rf, "rf_model",
                    signature=sig,
                    input_example=data["X_test"][:3]
                )
                rf_run_id = run.info.run_id
                logger.info(f"sklearn model logged with run_id: {rf_run_id}")

            with state_lock:
                state["sklearn_metrics"] = rf_metrics
                state["sklearn_run_id"] = rf_run_id
                state["sklearn_cm"] = rf_cm
                state["sklearn_model"] = rf

            push("sklearn_logged", {"run_id": rf_run_id, "metrics": rf_metrics})

        except Exception as e:
            err_msg = f"sklearn training failed: {str(e)}"
            logger.error(err_msg, exc_info=True)
            push("error", {"message": err_msg})
            with state_lock:
                state["error_message"] = err_msg
                state["status"] = "idle"
            raise

        # ================================================================
        # PYTORCH – MLP
        # ================================================================
        push("status", {"message": "Training MLP (pytorch flavor)…", "step": "pytorch"})
        logger.info("Training PyTorch model")

        epochs = int(params.get("epochs", 50))
        lr = float(params.get("lr", 0.001))
        hidden1 = int(params.get("hidden1", 64))
        hidden2 = int(params.get("hidden2", 32))

        def pytorch_cb(ev: str, d: Dict) -> None:
            """Callback for PyTorch training progress."""
            push(ev, d)

        try:
            with mlflow.start_run(run_name="pytorch_mlp") as run:
                mlflow.log_params({
                    "epochs": epochs,
                    "lr": lr,
                    "hidden1": hidden1,
                    "hidden2": hidden2,
                    "flavor": "mlflow.pytorch",
                })

                mlp, mlp_metrics, mlp_cm, mlp_preds = train_pytorch(
                    data, 
                    epochs=epochs, 
                    lr=lr, 
                    hidden1=hidden1, 
                    hidden2=hidden2, 
                    callback=pytorch_cb
                )

                # Log loss history
                loss_history = mlp_metrics.get("loss_history", [])
                if not isinstance(loss_history, list):
                    loss_history = []
                for i, loss in enumerate(loss_history, 1):
                    mlflow.log_metric("epoch_loss", loss, step=i)

                mlflow.log_metrics({
                    "accuracy": mlp_metrics["accuracy"],
                    "f1_score": mlp_metrics["f1"],
                    "log_loss": mlp_metrics["log_loss"],
                    "train_time": mlp_metrics["train_time"],
                })

                mlflow_pytorch.log_model(mlp, "mlp_model")
                mlp_run_id = run.info.run_id
                logger.info(f"PyTorch model logged with run_id: {mlp_run_id}")

            with state_lock:
                state["pytorch_metrics"] = mlp_metrics
                state["pytorch_run_id"] = mlp_run_id
                state["pytorch_cm"] = mlp_cm
                state["pytorch_model"] = mlp
                state["status"] = "ready"

            push("pytorch_logged", {"run_id": mlp_run_id, "metrics": mlp_metrics})
            push("complete", {"message": "Both models trained and logged to MLflow! ✓"})
            logger.info("Training completed successfully")

        except Exception as e:
            err_msg = f"PyTorch training failed: {str(e)}"
            logger.error(err_msg, exc_info=True)
            push("error", {"message": err_msg})
            with state_lock:
                state["error_message"] = err_msg
                state["status"] = "idle"
            raise

    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}", exc_info=True)
        with state_lock:
            state["status"] = "idle"
        if "error" not in str(e):  # Avoid double-logging
            push("error", {"message": f"Critical error: {str(e)}"})
        raise


# ============================================================================
# REST API Endpoints
# ============================================================================

@app.route("/", methods=["GET"])
def index():
    """Serve the single-page application."""
    try:
        return render_template("index.html")
    except Exception as e:
        logger.error(f"Failed to render index: {str(e)}")
        return f"Error loading application: {str(e)}", 500


@app.route("/api/status", methods=["GET"])
def get_status():
    """Get current training status.
    
    Returns:
        JSON response with status information
    """
    try:
        with state_lock:
            return jsonify({
                "status": state["status"],
                "error": state.get("error_message")
            }), 200
    except Exception as e:
        logger.error(f"Status check failed: {str(e)}")
        return jsonify({"error": "Failed to get status"}), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    """Lightweight health endpoint for frontend heartbeat checks."""
    try:
        with state_lock:
            app_status = state["status"]
        return jsonify({
            "status": "ok",
            "app_status": app_status,
            "queue_size": event_queue.qsize(),
            "timestamp": int(time.time())
        }), 200
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({"status": "error", "error": "Health check failed"}), 500


@app.route("/api/feature_info", methods=["GET"])
def feature_info():
    """Return feature metadata for dynamic slider rendering."""
    try:
        with state_lock:
            data = state.get("data")

        if data is None:
            data = load_and_split_data()

        return jsonify({
            "feature_names": data["feature_names"],
            "class_names": data["class_names"],
            "feature_min": data["feature_min"],
            "feature_max": data["feature_max"],
            "feature_mean": data["feature_mean"],
            "sample_count": len(data["X_test"]),
        }), 200
    except Exception as e:
        logger.error(f"Feature info retrieval failed: {str(e)}", exc_info=True)
        return jsonify({"error": "Failed to retrieve feature metadata"}), 500


@app.route("/api/samples", methods=["GET"])
def sample_presets():
    """Return sample records from the test split for one-click inference presets."""
    try:
        try:
            count = int(request.args.get("count", 5))
        except (TypeError, ValueError):
            count = 5
        count = max(1, min(count, 12))

        with state_lock:
            data = state.get("data")

        if data is None:
            data = load_and_split_data()

        scaler = data["scaler"]
        x_test_scaled = data["X_test"]
        y_test = data["y_test"]
        class_names = data["class_names"]

        if len(x_test_scaled) == 0:
            return jsonify({"samples": [], "class_names": class_names}), 200

        x_test_raw = scaler.inverse_transform(x_test_scaled)
        indices = np.linspace(
            0,
            len(x_test_raw) - 1,
            num=min(count, len(x_test_raw)),
            dtype=int,
        ).tolist()

        samples = []
        for idx in indices:
            features = [round(float(v), 4) for v in x_test_raw[idx].tolist()]
            label_idx = int(y_test[idx])
            samples.append({
                "sample_id": idx,
                "label_index": label_idx,
                "label": class_names[label_idx],
                "features": features,
            })

        return jsonify({"samples": samples, "class_names": class_names}), 200
    except Exception as e:
        logger.error(f"Sample preset retrieval failed: {str(e)}", exc_info=True)
        return jsonify({"error": "Failed to load sample presets"}), 500


@app.route("/api/train", methods=["POST"])
def start_training():
    """Start training both models.
    
    Expected JSON payload:
        {
            "n_estimators": int (10-300),
            "max_depth": int (0-20),
            "epochs": int (10-200),
            "lr": float (0.0001-0.01),
            "hidden1": int (16-256),
            "hidden2": int (8-128)
        }
    
    Returns:
        JSON response with training status
    """
    try:
        # Validate request
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
        
        params = request.get_json() or {}
        
        # Validate parameters
        is_valid, error_msg = validate_training_params(params)
        if not is_valid:
            logger.warning(f"Invalid training parameters: {error_msg}")
            return jsonify({"error": error_msg}), 400
        
        # Check if already training
        with state_lock:
            if state["status"] == "training":
                return jsonify({"error": "Training already in progress"}), 409
            state["status"] = "training"
            state["error_message"] = None
        
        logger.info(f"Training started with params: {params}")
        
        # Start training thread
        t = threading.Thread(target=run_training, args=(params,), daemon=True)
        t.start()
        
        return jsonify({"message": "Training started successfully"}), 202
        
    except Exception as e:
        logger.error(f"Training start failed: {str(e)}", exc_info=True)
        with state_lock:
            state["status"] = "idle"
        return jsonify({"error": f"Failed to start training: {str(e)}"}), 500


@app.route("/api/results", methods=["GET"])
def get_results():
    """Get training results and metrics.
    
    Returns:
        JSON response with trained model results
    """
    try:
        with state_lock:
            if state["status"] != "ready":
                return jsonify({
                    "error": "Models not ready. Training status: " + state["status"]
                }), 400
            
            if not state.get("sklearn_metrics") or not state.get("pytorch_metrics"):
                return jsonify({
                    "error": "Incomplete training results"
                }), 400
            
            return jsonify({
                "sklearn": {
                    "metrics": state["sklearn_metrics"],
                    "run_id": state["sklearn_run_id"],
                    "params": {
                        "n_estimators": state["params"].get("n_estimators"),
                        "max_depth": state["params"].get("max_depth") or "None",
                    },
                },
                "pytorch": {
                    "metrics": state["pytorch_metrics"],
                    "run_id": state["pytorch_run_id"],
                    "params": {
                        "epochs": state["params"].get("epochs"),
                        "lr": state["params"].get("lr"),
                        "hidden1": state["params"].get("hidden1"),
                        "hidden2": state["params"].get("hidden2"),
                    },
                },
            }), 200
    except Exception as e:
        logger.error(f"Results retrieval failed: {str(e)}")
        return jsonify({"error": "Failed to get results"}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    """Get predictions from both models.
    
    Expected JSON payload:
        {
            "features": [f1, f2, ..., f13]  # 13 wine features
        }
    
    Returns:
        JSON response with predictions from both models
    """
    try:
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
        
        data = request.get_json() or {}
        
        if "features" not in data:
            return jsonify({"error": "Missing 'features' in request"}), 400
        
        features = data["features"]
        
        if not isinstance(features, (list, tuple)) or len(features) != 13:
            return jsonify({"error": "Features must be a list of 13 values"}), 400
        
        with state_lock:
            if state["status"] != "ready":
                return jsonify({
                    "error": "Models not trained yet"
                }), 400
            
            rf = state.get("sklearn_model")
            mlp = state.get("pytorch_model")
            class_names = state.get("data", {}).get("class_names", ["0", "1", "2"])
            scaler = state.get("data", {}).get("scaler")
            
            if not all([rf, mlp, scaler]):
                return jsonify({"error": "Models not fully initialized"}), 500

        assert rf is not None
        assert mlp is not None
        assert scaler is not None
        
        try:
            # Prepare features
            features_array = np.array(features, dtype=float).reshape(1, -1)
            if not np.isfinite(features_array).all():
                return jsonify({"error": "Features must contain finite numeric values only"}), 400
            features_scaled = scaler.transform(features_array)
            
            # sklearn prediction
            rf_probs = rf.predict_proba(features_scaled)[0].tolist()
            rf_pred = int(np.argmax(rf_probs))
            
            # PyTorch prediction
            mlp.eval()
            with torch.no_grad():
                logits = mlp(torch.FloatTensor(features_scaled))
                mlp_probs = torch.softmax(logits, dim=1).numpy()[0].tolist()
            mlp_pred = int(np.argmax(mlp_probs))
            
            logger.debug(f"Predictions - sklearn: {rf_pred}, pytorch: {mlp_pred}")
            
            return jsonify({
                "sklearn": {
                    "pred": rf_pred,
                    "label": class_names[rf_pred],
                    "probs": rf_probs
                },
                "pytorch": {
                    "pred": mlp_pred,
                    "label": class_names[mlp_pred],
                    "probs": mlp_probs
                },
                "class_names": class_names,
            }), 200
        
        except ValueError as e:
            logger.error(f"Prediction computation failed: {str(e)}")
            return jsonify({"error": f"Computation error: {str(e)}"}), 500
            
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/api/confusion_matrix/<flavor>", methods=["GET"])
def confusion_matrix_img(flavor: str):
    """Get confusion matrix image for a model flavor.
    
    Args:
        flavor: Model flavor ('sklearn' or 'pytorch')
        
    Returns:
        JSON response with base64-encoded image
    """
    try:
        if flavor not in ("sklearn", "pytorch"):
            return jsonify({"error": "Invalid flavor. Must be 'sklearn' or 'pytorch'"}), 400
        
        with state_lock:
            b64 = state.get(f"{flavor}_cm")
        
        if not b64:
            return jsonify({"error": f"Confusion matrix not available for {flavor}"}), 404
        
        return jsonify({"image": b64}), 200
    except Exception as e:
        logger.error(f"Confusion matrix retrieval failed: {str(e)}")
        return jsonify({"error": "Failed to get confusion matrix"}), 500


@app.route("/api/mlmodel_yaml/<flavor>", methods=["GET"])
def mlmodel_yaml(flavor: str):
    """Get MLmodel YAML configuration for a trained model.
    
    Args:
        flavor: Model flavor ('sklearn' or 'pytorch')
        
    Returns:
        JSON response with YAML content
    """
    try:
        if flavor not in ("sklearn", "pytorch"):
            return jsonify({"error": "Invalid flavor"}), 400

        mlmodel_path, content = _latest_mlmodel_for_flavor(flavor)
        if mlmodel_path is None or content is None:
            logger.warning(f"MLmodel file not found for {flavor}")
            return jsonify({"error": f"MLmodel file not found for {flavor}"}), 404

        logger.debug(f"Retrieved MLmodel for {flavor}: {mlmodel_path}")
        return jsonify({"yaml": content, "path": str(mlmodel_path)}), 200
            
    except Exception as e:
        logger.error(f"YAML retrieval failed: {str(e)}")
        return jsonify({"error": "Failed to get YAML"}), 500


@app.route("/api/model_artifacts/<flavor>", methods=["GET"])
def model_artifacts(flavor: str):
    """Return text-based artifacts for the latest model of a flavor."""
    try:
        if flavor not in ("sklearn", "pytorch"):
            return jsonify({"error": "Invalid flavor"}), 400

        mlmodel_path, mlmodel_content = _latest_mlmodel_for_flavor(flavor)
        if mlmodel_path is None or mlmodel_content is None:
            return jsonify({"error": f"Artifacts not found for {flavor}"}), 404

        artifact_dir = mlmodel_path.parent
        artifacts = {
            "MLmodel": mlmodel_content,
            "requirements.txt": _safe_read_text(artifact_dir / "requirements.txt"),
            "conda.yaml": _safe_read_text(artifact_dir / "conda.yaml"),
            "python_env.yaml": _safe_read_text(artifact_dir / "python_env.yaml"),
        }

        return jsonify({
            "flavor": flavor,
            "artifact_dir": str(artifact_dir),
            "artifacts": artifacts,
        }), 200
    except Exception as e:
        logger.error(f"Artifact retrieval failed: {str(e)}", exc_info=True)
        return jsonify({"error": "Failed to retrieve model artifacts"}), 500


@app.route("/api/runs/recent", methods=["GET"])
def recent_runs():
    """Return recent MLflow runs for the configured experiment."""
    try:
        try:
            limit = int(request.args.get("limit", 10))
        except (TypeError, ValueError):
            limit = 10
        limit = max(1, min(limit, 30))

        experiment = mlflow_client.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            return jsonify({"runs": [], "experiment": EXPERIMENT_NAME}), 200

        runs = mlflow_client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=limit,
        )

        payload = [_serialize_run(run) for run in runs]
        return jsonify({
            "experiment": EXPERIMENT_NAME,
            "experiment_id": experiment.experiment_id,
            "runs": payload,
        }), 200
    except Exception as e:
        logger.error(f"Recent runs retrieval failed: {str(e)}", exc_info=True)
        return jsonify({"error": "Failed to retrieve recent runs"}), 500


@app.route("/api/runs/compare", methods=["POST"])
def compare_runs():
    """Compare two MLflow runs and return a winner signal."""
    try:
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400

        body = request.get_json() or {}
        run_id_a = body.get("run_id_a")
        run_id_b = body.get("run_id_b")

        if not run_id_a or not run_id_b:
            return jsonify({"error": "run_id_a and run_id_b are required"}), 400

        run_a = _serialize_run(mlflow_client.get_run(run_id_a))
        run_b = _serialize_run(mlflow_client.get_run(run_id_b))

        score_a = _run_score(run_a)
        score_b = _run_score(run_b)

        if score_a == score_b:
            winner = "tie"
            winner_run_id = None
        elif score_a > score_b:
            winner = "run_a"
            winner_run_id = run_a["run_id"]
        else:
            winner = "run_b"
            winner_run_id = run_b["run_id"]

        return jsonify({
            "run_a": run_a,
            "run_b": run_b,
            "score": {
                "run_a": score_a,
                "run_b": score_b,
            },
            "winner": winner,
            "winner_run_id": winner_run_id,
        }), 200
    except Exception as e:
        logger.error(f"Run comparison failed: {str(e)}", exc_info=True)
        return jsonify({"error": "Failed to compare runs"}), 500


@app.route("/api/reset", methods=["POST"])
def reset():
    """Reset all training state and clear event queue.
    
    Returns:
        JSON response with reset status
    """
    try:
        with state_lock:
            for key in ("sklearn_metrics", "pytorch_metrics", "sklearn_run_id",
                       "pytorch_run_id", "sklearn_cm", "pytorch_cm",
                       "sklearn_model", "pytorch_model", "data"):
                state[key] = None
            state["status"] = "idle"
            state["params"] = {}
            state["error_message"] = None
        
        # Clear event queue
        while not event_queue.empty():
            try:
                event_queue.get_nowait()
            except queue.Empty:
                break
        
        logger.info("Application state reset")
        return jsonify({"message": "Reset complete"}), 200
    except Exception as e:
        logger.error(f"Reset failed: {str(e)}")
        return jsonify({"error": "Failed to reset"}), 500


# ============================================================================
# Error Handlers
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({"error": "Internal server error"}), 500


# ============================================================================
# Application Entry Point
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Multi-Flavor Model Logging System")
    print("  Server running at http://localhost:{}".format(config.FLASK_PORT))
    print("=" * 60 + "\n")
    
    if config.VERBOSE_LOGGING:
        config.log_config()
    
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        threaded=True,
        use_reloader=False
    )
