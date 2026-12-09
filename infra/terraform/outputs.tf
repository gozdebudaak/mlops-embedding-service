# Outputs are how the rest of the project learns what Terraform created. The
# Makefile reads them ("terraform output"), so no address, account or region
# is written a second time anywhere.

output "region" {
  description = "AWS region of the resources"
  value       = var.region
}

output "ecr_repository_url" {
  description = "Address of the image repository: <account>.dkr.ecr.<region>.amazonaws.com/embedding-service"
  value       = aws_ecr_repository.service.repository_url
}
