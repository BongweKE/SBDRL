# Use official lightweight Python image
FROM python:3.10-slim

# Allow statements and log messages to immediately appear in the Knative logs
ENV PYTHONUNBUFFERED=True

# Copy local code to the container image
ENV APP_HOME=/app
WORKDIR $APP_HOME

# Install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the app
COPY . ./

# Run the web service on container startup Using uvicorn.
# Use $PORT environment variable, default to 8080.
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}
