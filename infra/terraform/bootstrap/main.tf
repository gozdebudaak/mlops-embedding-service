# The bucket that holds the Terraform state of this project.
#
# Terraform keeps a record of what it has created (the state). The main
# configuration, one directory up, keeps that record in an S3 bucket, so the
# bucket has to exist before the main configuration can be initialised. This
# small configuration creates it, once per AWS account.
#
# Its own state is a local file in this directory, which is not in git. It
# describes one bucket, and the bucket can be found again by its name.
#
#   terraform -chdir=infra/terraform/bootstrap init
#   terraform -chdir=infra/terraform/bootstrap plan
#   terraform -chdir=infra/terraform/bootstrap apply

terraform {
  required_version = ">= 1.16"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.67"
    }
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project   = "mlops-embedding-service"
      ManagedBy = "terraform"
    }
  }
}

variable "region" {
  description = "AWS region of the state bucket"
  type        = string
  default     = "eu-central-1"
}

data "aws_caller_identity" "current" {}

# Bucket names are unique across all AWS accounts, so the name carries the
# account ID. It is read when Terraform runs and written nowhere in this
# repository. "make tf-init" builds the same name; change both together.
#
# S3 encrypts every object at rest by default, so there is no setting for it.
resource "aws_s3_bucket" "state" {
  bucket = "embedding-service-tfstate-${data.aws_caller_identity.current.account_id}"

  # Lets "terraform destroy" delete the bucket together with every version of
  # the state in it. Right for an environment that lives for two days. In
  # production: false, and "lifecycle { prevent_destroy = true }".
  force_destroy = true
}

# Every write of the state keeps the version before it, so a state that was
# damaged or overwritten can be taken back.
resource "aws_s3_bucket_versioning" "state" {
  bucket = aws_s3_bucket.state.id

  versioning_configuration {
    status = "Enabled"
  }
}

# The state lists every resource with all of its attributes, a password
# included when a resource has one. Nobody outside the account may read it,
# whatever a bucket policy or an object ACL says later.
resource "aws_s3_bucket_public_access_block" "state" {
  bucket = aws_s3_bucket.state.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

output "state_bucket" {
  description = "Name of the bucket that holds the Terraform state"
  value       = aws_s3_bucket.state.bucket
}
