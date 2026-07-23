output "artifact_registry_repo_url" {
  description = "The URL of the Artifact Registry repository."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.repo.name}"
}

output "cloud_run_service_url" {
  description = "The public URL of the deployed Cloud Run service."
  value       = google_cloud_run_v2_service.app.uri
}
