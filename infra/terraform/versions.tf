terraform {
  required_version = ">= 1.16"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.67"
    }
  }

  # Where the state is kept: one object in the bucket that
  # infra/terraform/bootstrap creates. The name of the bucket is not written
  # here, because it contains the account ID; "make tf-init" passes it.
  #
  # use_lockfile: before Terraform changes anything it writes a lock object
  # next to the state and removes it when it is done. A second run at the
  # same time finds the lock and stops, so two people (or a person and a
  # pipeline) cannot change the same infrastructure at once.
  backend "s3" {
    key          = "embedding-service/terraform.tfstate"
    region       = "eu-central-1"
    use_lockfile = true
  }
}
