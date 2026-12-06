{{/*
Named pieces of text that the other templates include. A file whose name
starts with "_" produces no manifest of its own.
*/}}

{{/*
Labels that find the pods of this release. Deployment and Service select by
them, and the selector of a Deployment cannot be changed later, so only what
never changes is in here: the chart and the release.
*/}}
{{- define "embedding-service.selectorLabels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Labels on every object of the release: the selector labels plus information
for people and tools.
*/}}
{{- define "embedding-service.labels" -}}
{{ include "embedding-service.selectorLabels" . }}
app.kubernetes.io/version: {{ .Values.image.tag | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}
