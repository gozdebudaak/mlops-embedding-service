# How a pod of the service gets the right to read the model bucket, without a
# key anywhere ("IAM roles for service accounts", IRSA).
#
# Kubernetes gives every pod a signed token that says which service account
# the pod runs as. The cluster publishes the public keys those tokens are
# signed with at an address of its own (its OIDC issuer). Three things connect
# that to IAM:
#
#   1. IAM is told to trust tokens of this cluster    (the OIDC provider)
#   2. a role says which service account may take it  (the trust policy)
#   3. the role says what its holder may do           (the permission policy)
#
# In the cluster, the service account names the role (an annotation, set by
# the Helm chart). EKS then puts the token and the role's name into the pod,
# and the AWS client in the service exchanges the token for credentials of
# the role that are valid for an hour and renewed by themselves.

locals {
  # The issuer without "https://", as IAM writes it in conditions.
  oidc_issuer = replace(aws_eks_cluster.this.identity[0].oidc[0].issuer, "https://", "")

  # Where the service runs in the cluster. The chart installs into this
  # namespace and names its service account after the release.
  service_namespace = "embedding"
  service_account   = "embedding-service"
}

# 1. IAM trusts tokens that this cluster signed, when they are meant for AWS
# ("sts.amazonaws.com" is the audience written into such a token).
resource "aws_iam_openid_connect_provider" "cluster" {
  url            = aws_eks_cluster.this.identity[0].oidc[0].issuer
  client_id_list = ["sts.amazonaws.com"]
}

# 2. Who may take the role: a token of this cluster, for one service account
# in one namespace. Without the "sub" condition every pod of the cluster
# could take it, which would be the node role again by another road.
resource "aws_iam_role" "model_reader" {
  name = "embedding-service-model-reader"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Action    = "sts:AssumeRoleWithWebIdentity"
        Principal = { Federated = aws_iam_openid_connect_provider.cluster.arn }
        Condition = {
          StringEquals = {
            "${local.oidc_issuer}:sub" = "system:serviceaccount:${local.service_namespace}:${local.service_account}"
            "${local.oidc_issuer}:aud" = "sts.amazonaws.com"
          }
        }
      },
    ]
  })
}

# 3. What the holder may do: read released models, and nothing else. It
# cannot write or delete a release, and it cannot read any other bucket.
resource "aws_iam_role_policy" "model_reader" {
  name = "read-released-models"
  role = aws_iam_role.model_reader.name

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadReleases"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.models.arn}/releases/*"
      },
      {
        # Not needed to read a file. With it, S3 answers "no such file" for
        # a version that was not published; without it the answer is "access
        # denied", which sends the person on call looking in the wrong place.
        # It shows the names of the files in this bucket, not their content.
        Sid      = "TellMissingFromForbidden"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.models.arn
      },
    ]
  })
}
