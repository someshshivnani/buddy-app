variable "project_id" {
  type        = string
  description = "The Google Cloud Project ID where resources will be deployed."
}

variable "region" {
  type        = string
  description = "The Google Cloud region to deploy resources to."
  default     = "us-central1"
}

variable "app_name" {
  type        = string
  description = "The name of the application."
  default     = "buddy-app"
}
