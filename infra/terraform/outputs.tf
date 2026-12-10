# Outputs are how the rest of the project learns what Terraform created. The
# Makefile reads them ("terraform output"), so no address, account or region
# is written a second time anywhere.

output "region" {
  description = "AWS region of the resources"
  value       = var.region
}

output "cluster_name" {
  description = "Name of the EKS cluster"
  value       = aws_eks_cluster.this.name
}

output "model_reader_role_arn" {
  description = "ARN of the role the pods of the service read the model bucket with"
  value       = aws_iam_role.model_reader.arn
}

output "model_bucket" {
  description = "Name of the bucket that holds the released models"
  value       = aws_s3_bucket.models.bucket
}

output "ecr_repository_url" {
  description = "Address of the image repository: <account>.dkr.ecr.<region>.amazonaws.com/embedding-service"
  value       = aws_ecr_repository.service.repository_url
}
