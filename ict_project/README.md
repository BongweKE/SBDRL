# ICT Silver Bullet - GCP Deployment Guide

This repository contains the split microservice architecture for the ICT Silver Bullet deep reinforcement learning agent.

## Folder Structure
- `/backend`: The FastAPI inference engine. Loads models, fetches GCP data, and runs the forward pass.
- `/frontend`: The Streamlit dashboard. A professional UI that queries the backend for real-time predictions.

## Prerequisites
- Google Cloud CLI (`gcloud`) installed and authenticated.
- A GCP Project with Billing and Cloud Run API enabled.
- A Google Cloud Storage Bucket containing your historical price data (`DAT_MT_SPXUSD_M1.csv`).

---

## 🚀 1. Deploy the Backend (FastAPI)

1. **Place your trained models** (`rppo_ict.zip` and `a2c_ict.zip`) into the `backend/models/` directory before deploying.
2. **Navigate to the backend directory:**
   ```bash
   cd backend
   ```
3. **Deploy to Cloud Run:**
   ```bash
   gcloud run deploy sbdrl-api \
       --source . \
       --region us-central1 \
       --allow-unauthenticated \
       --memory 2Gi \
       --cpu 2 \
       --set-env-vars GCP_BUCKET_NAME="your-bucket-name",GCP_BLOB_NAME="your-data-path.csv"
   ```
4. **Copy the Service URL** provided by Cloud Run upon successful deployment (e.g., `https://sbdrl-api-xyz-uc.a.run.app`).

---

## 🎨 2. Deploy the Frontend (Streamlit)

1. **Navigate to the frontend directory:**
   ```bash
   cd ../frontend
   ```
2. **Deploy to Cloud Run**, passing the backend API URL as an environment variable:
   ```bash
   gcloud run deploy sbdrl-ui \
       --source . \
       --region us-central1 \
       --allow-unauthenticated \
       --memory 1Gi \
       --cpu 1 \
       --set-env-vars API_URL="https://sbdrl-api-xyz-uc.a.run.app"
   ```
3. **Click the URL** provided to view your live Streamlit dashboard!

---

## 📈 3. Monitoring with TensorBoard

Cloud Run is stateless. If you want to visualize training logs via TensorBoard:
1. Ensure your training script writes TensorBoard logs directly to a Google Cloud Storage bucket (e.g., `gs://your-bucket-name/tensorboard_logs`).
2. Run TensorBoard locally or via a separate Cloud Run instance directly pointed at that bucket:
   ```bash
   tensorboard --logdir gs://your-bucket-name/tensorboard_logs --port 8080
   ```
   *(You can deploy this as a 3rd Cloud Run service using the official TensorBoard docker image if you want it hosted online 24/7).*
