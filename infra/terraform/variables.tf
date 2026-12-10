variable "region" {
  description = "AWS region for all resources"
  type        = string
  default     = "eu-central-1"
}

variable "kubernetes_version" {
  description = "Kubernetes version of the EKS cluster; the version of the local cluster"
  type        = string
  default     = "1.37"
}

# 4 CPUs and 8 GiB, not burstable. A pod of the service asks for one whole
# CPU, and the system pods of a node take a part of one: a node with 2 CPUs
# holds one pod of the service, a node with 4 holds three. Two nodes hold the
# five pods the autoscaler may ask for, the load generator and the monitoring.
variable "node_instance_type" {
  description = "EC2 instance type of the nodes (arm64)"
  type        = string
  default     = "c7g.xlarge"
}

variable "node_count" {
  description = "Number of nodes"
  type        = number
  default     = 2
}

variable "api_allowed_cidrs" {
  description = "Address ranges that may reach the API server of the cluster"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}
