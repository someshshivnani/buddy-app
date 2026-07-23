# Enable required Google Cloud APIs
resource "google_project_service" "apis" {
  for_each = toset([
    "artifactregistry.googleapis.com",
    "run.googleapis.com"
  ])
  service            = each.key
  disable_on_destroy = false
}

# Create an Artifact Registry repository to hold the container image
resource "google_artifact_registry_repository" "repo" {
  depends_on    = [google_project_service.apis]
  location      = var.region
  repository_id = var.app_name
  description   = "Docker repository for ${var.app_name}"
  format        = "DOCKER"
}

# Create the Google Cloud Run Service
# Note: We bootstrap with a standard hello-world image so that Terraform can provision the
# service. Once the real container is pushed to Artifact Registry, you can update the image name here.
resource "google_cloud_run_v2_service" "app" {
  depends_on = [google_project_service.apis]
  name       = var.app_name
  location   = var.region
  ingress    = "INGRESS_TRAFFIC_ALL"

  template {
    containers {
      image = "us-docker.pkg.dev/cloudrun/container/hello" # Placeholder bootstrap image
      
      ports {
        container_port = 8000
      }

      env {
        name  = "HOST"
        value = "0.0.0.0"
      }

      env {
        name  = "PORT"
        value = "8000"
      }
    }
  }

  lifecycle {
    ignore_changes = [
      template[0].containers[0].image, # Allow CI/CD or docker push commands to update the image without Terraform reverting it
    ]
  }
}

# Allow public (unauthenticated) traffic to access the service
resource "google_cloud_run_v2_service_iam_member" "public_access" {
  name     = google_cloud_run_v2_service.app.name
  location = google_cloud_run_v2_service.app.location
  role     = "roles/run.viewer"
  member   = "allUsers"
}
