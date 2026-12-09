# The bucket the pods read the released models from.
#
# The model registry (MLflow) stays where the models are built. A version
# that is released is copied here ("make publish"), as one folder:
#
#   releases/<model name>/<version>/release.json
#   releases/<model name>/<version>/classifier/...
#   releases/<model name>/<version>/catalog/...
#
# A pod is given a version number and reads that folder at startup. It needs
# no registry and no database to start, only this bucket.

data "aws_caller_identity" "current" {}

# Bucket names are unique across all AWS accounts, so the account ID is part
# of the name. It is read from the credentials at run time and is written in
# no file.
resource "aws_s3_bucket" "models" {
  bucket = "embedding-service-models-${data.aws_caller_identity.current.account_id}"

  # Lets "terraform destroy" delete the bucket together with the releases in
  # it. Right for an environment that lives for two days. In production:
  # false.
  force_destroy = true
}

# A release is written once and never changed (the publish step refuses a
# version that exists). Versioning is the second line of defence: a file
# that is overwritten or deleted by mistake, or by someone with too many
# rights, can be brought back.
resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id

  versioning_configuration {
    status = "Enabled"
  }
}

# A model is the result of the company's data. Nothing in this bucket is
# public, and no later policy or ACL can make it so.
resource "aws_s3_bucket_public_access_block" "models" {
  bucket = aws_s3_bucket.models.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
