#!/bin/sh
# List what this project still has in AWS. Reads only, changes nothing.
#
# After "make tf-destroy" the answer should be: nothing but the bucket of
# the Terraform state. "Destroy complete" covers what Terraform created. A
# cluster creates resources of its own (a load balancer for a Service, a
# volume for a claim, network interfaces for pods), and a control plane or a
# node that is left running costs the same with or without a state file. So
# the question is put to AWS, not to Terraform, in three ways:
#   by name        what the configuration names (cluster, roles, repository)
#   by tag         "Project", which Terraform puts on all it creates, and
#                  "eks:cluster-name", which EKS puts on the nodes
#   by network     whatever still sits in the VPC of the project
#
# Run with:  make aws-leftovers          (or: infra/aws-leftovers.sh <region>)

set -u

PROJECT=mlops-embedding-service # the "Project" tag (infra/terraform/providers.tf)
NAME=embedding-service          # cluster, repository and the prefix of roles and buckets
REGION=${1:-eu-central-1}       # the default of infra/terraform/variables.tf

export AWS_DEFAULT_REGION="$REGION"
export AWS_PAGER=""

found=0

# report <what> <id>...   one line per id; "None" is how the CLI prints "nothing"
report() {
    what=$1
    shift
    for id in "$@"; do
        [ "$id" = None ] && continue
        printf '  %-28s %s\n' "$what" "$id"
        found=$((found + 1))
    done
}

ask() { aws "$@" --output text 2>/dev/null; }

echo "Looking in $REGION for what \"$PROJECT\" has left:"

# ---- By name
report "EKS cluster" $(ask eks list-clusters --query "clusters[?@=='$NAME']")
report "ECR repository" $(ask ecr describe-repositories --query "repositories[?repositoryName=='$NAME'].repositoryName")
report "IAM role" $(ask iam list-roles --query "Roles[?starts_with(RoleName, '$NAME-')].RoleName")
report "log group" $(ask logs describe-log-groups --log-group-name-prefix "/aws/eks/$NAME/" --query "logGroups[].logGroupName")
for arn in $(ask iam list-open-id-connect-providers --query "OpenIDConnectProviderList[].Arn"); do
    owner=$(ask iam list-open-id-connect-provider-tags --open-id-connect-provider-arn "$arn" --query "Tags[?Key=='Project'].Value")
    [ "$owner" = "$PROJECT" ] && report "OIDC provider" "${arn##*/}"
done
state_bucket=""
for bucket in $(ask s3api list-buckets --query "Buckets[?starts_with(Name, '$NAME-')].Name"); do
    case $bucket in
    "$NAME"-tfstate-*) state_bucket=$bucket ;;
    *) report "S3 bucket" "$bucket" ;;
    esac
done

# ---- By tag
report "EC2 instance (node)" $(ask ec2 describe-instances \
    --filters "Name=tag:eks:cluster-name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query "Reservations[].Instances[].InstanceId")
report "volume of the cluster" $(ask ec2 describe-volumes \
    --filters "Name=tag-key,Values=kubernetes.io/cluster/$NAME" --query "Volumes[].VolumeId")

# ---- By network: a VPC cannot be deleted while something is in it, so what
# is listed here is also the reason when "terraform destroy" stops halfway.
for vpc in $(ask ec2 describe-vpcs --filters "Name=tag:Project,Values=$PROJECT" --query "Vpcs[].VpcId"); do
    report "VPC" "$vpc"
    in_vpc="Name=vpc-id,Values=$vpc"
    report "  network interface" $(ask ec2 describe-network-interfaces --filters "$in_vpc" --query "NetworkInterfaces[].NetworkInterfaceId")
    report "  security group" $(ask ec2 describe-security-groups --filters "$in_vpc" --query "SecurityGroups[?GroupName!='default'].GroupName")
    report "  NAT gateway" $(ask ec2 describe-nat-gateways --filter "$in_vpc" "Name=state,Values=pending,available" --query "NatGateways[].NatGatewayId")
    report "  load balancer" $(ask elbv2 describe-load-balancers --query "LoadBalancers[?VpcId=='$vpc'].LoadBalancerName")
    report "  load balancer (classic)" $(ask elb describe-load-balancers --query "LoadBalancerDescriptions[?VPCId=='$vpc'].LoadBalancerName")
done

# ---- Not tied to the project, but the two things a deleted cluster most
# often leaves behind, and both cost money while nobody uses them.
loose=$(ask ec2 describe-volumes --filters "Name=status,Values=available" --query "length(Volumes)")
addresses=$(ask ec2 describe-addresses --query "length(Addresses[?AssociationId==null])")
[ "${loose:-0}" = 0 ] || echo "  note: $loose volume(s) in the region are attached to nothing (this project's or not)"
[ "${addresses:-0}" = 0 ] || echo "  note: $addresses Elastic IP(s) in the region are attached to nothing (this project's or not)"

echo
if [ -n "$state_bucket" ]; then
    echo "Kept on purpose: $state_bucket (the Terraform state; infra/terraform/bootstrap)."
fi
if [ "$found" -eq 0 ]; then
    echo "Nothing else is left."
else
    echo "$found resource(s) of the project exist."
    exit 1
fi
