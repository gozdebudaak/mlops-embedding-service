# The Kubernetes cluster: a control plane that AWS runs, and nodes that are
# EC2 machines of this account.
#
# Both cost money for every hour they exist, with or without pods:
# the control plane a fixed price, the nodes the price of their machines.
# "terraform destroy" ends both.

# ---- Control plane

# The role the control plane acts with in this account: it creates network
# interfaces in the subnets, and reads what it needs about the nodes.
resource "aws_iam_role" "cluster" {
  name = "embedding-service-eks-cluster"

  # Who may take this role: the EKS service, nobody else.
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action    = "sts:AssumeRole"
        Effect    = "Allow"
        Principal = { Service = "eks.amazonaws.com" }
      },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "cluster" {
  role       = aws_iam_role.cluster.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

resource "aws_eks_cluster" "this" {
  name     = "embedding-service"
  role_arn = aws_iam_role.cluster.arn

  # The version of the local cluster (k8s/kind-cluster.yaml), so that what was
  # tested there behaves the same here. AWS supports a version for about 14
  # months; after that the cluster costs five times as much per hour until
  # it is upgraded.
  version = var.kubernetes_version

  vpc_config {
    subnet_ids = [for subnet in aws_subnet.public : subnet.id]

    # The API server has an address on the internet, so that kubectl on a
    # laptop reaches it. It answers nobody without AWS credentials that the
    # cluster knows (see access_config). In production: private only, or
    # limited to the addresses of the company.
    endpoint_public_access = true
    public_access_cidrs    = var.api_allowed_cidrs
    # Nodes talk to the API server inside the VPC, not over the internet.
    endpoint_private_access = true
  }

  access_config {
    # Who may use the cluster is kept in EKS itself ("access entries"),
    # not in a ConfigMap inside the cluster that a mistake can lock
    # everybody out of.
    authentication_mode = "API"
    # The identity that creates the cluster becomes its administrator.
    bootstrap_cluster_creator_admin_permissions = true
  }

  # The role must be able to act before the cluster is created, and must
  # still be able to when the cluster is deleted.
  depends_on = [aws_iam_role_policy_attachment.cluster]
}

# ---- Nodes

locals {
  # What every node may do: join the cluster, pull images from the registry
  # of the account, and give pods their network addresses. Reading the model
  # bucket is not in the list: that right belongs to the pods of the service
  # alone, not to everything that runs on a node (step 4.6).
  node_policy_arns = [
    "arn:aws:iam::aws:policy/AmazonEKSWorkerNodePolicy",
    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryPullOnly",
    "arn:aws:iam::aws:policy/AmazonEKS_CNI_Policy",
  ]
}

resource "aws_iam_role" "node" {
  name = "embedding-service-eks-node"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action    = "sts:AssumeRole"
        Effect    = "Allow"
        Principal = { Service = "ec2.amazonaws.com" }
      },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "node" {
  for_each = toset(local.node_policy_arns)

  role       = aws_iam_role.node.name
  policy_arn = each.value
}

# A managed node group: AWS creates the machines from its own image, joins
# them to the cluster and replaces one that fails. What is left to decide is
# their kind and their number.
resource "aws_eks_node_group" "this" {
  cluster_name    = aws_eks_cluster.this.name
  node_group_name = "default"
  node_role_arn   = aws_iam_role.node.arn
  subnet_ids      = [for subnet in aws_subnet.public : subnet.id]

  # The image of the service is built for arm64 (on an Apple laptop), so the
  # nodes are arm64 machines (Graviton) and no second build is needed.
  ami_type       = "AL2023_ARM_64_STANDARD"
  instance_types = [var.node_instance_type]
  # Machines at the normal price, which AWS does not take back. Spot machines
  # cost a third and can disappear with two minutes of warning: wrong for a
  # load test whose numbers should mean something.
  capacity_type = "ON_DEMAND"
  # Room for the system images and the image of the service (2.6 GB unpacked).
  disk_size = 20

  # A fixed number of nodes. Nothing adds a node when pods do not fit (no
  # Cluster Autoscaler, no Karpenter); "max_size" only allows a change by hand.
  scaling_config {
    desired_size = var.node_count
    min_size     = var.node_count
    max_size     = var.node_count + 1
  }

  # When the node image is updated, one node at a time is replaced.
  update_config {
    max_unavailable = 1
  }

  depends_on = [aws_iam_role_policy_attachment.node]
}
