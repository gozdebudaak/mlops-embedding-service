# The registry the nodes pull the image of the service from.
resource "aws_ecr_repository" "service" {
  name = "embedding-service"

  # A tag can be pushed once and never again. Kubernetes compares image
  # names, not content (README, "Image tags"): a tag that could be overwritten
  # would let two pods of "the same image" run different code. Locally the
  # Makefile keeps the rule; here the registry enforces it.
  image_tag_mutability = "IMMUTABLE"

  # Every pushed image is checked for known vulnerabilities in the packages of
  # its operating system.
  image_scanning_configuration {
    scan_on_push = true
  }

  # Lets "terraform destroy" delete the repository together with the images
  # in it. Right for an environment that lives for two days. In production:
  # false.
  force_delete = true
}
