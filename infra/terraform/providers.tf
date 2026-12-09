# Credentials come from the environment (AWS_PROFILE, or the variables a
# pipeline sets). Nothing in these files names a profile, a key or an account.
provider "aws" {
  region = var.region

  # Every resource gets these tags without repeating them. They answer "what
  # is this and who made it" in the console and on the bill, and they are how
  # the last step finds anything that was left behind.
  default_tags {
    tags = {
      Project   = "mlops-embedding-service"
      ManagedBy = "terraform"
    }
  }
}
