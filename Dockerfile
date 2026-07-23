FROM python:3.11-slim

# Set environment variables
ENV HOST=0.0.0.0
ENV PORT=8000
ENV PYTHONUNBUFFERED=1

# Set the working directory in the container
WORKDIR /workspace

# Copy the application source code into the container
COPY . .

# Expose the application port
EXPOSE 8000

# Start the application
CMD ["python", "app/server.py"]
