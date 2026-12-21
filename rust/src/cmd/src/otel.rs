// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Process-wide OTLP tracing for the Rust frontend.

use std::str::FromStr;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use opentelemetry::KeyValue;
use opentelemetry_otlp::{SpanExporter, WithExportConfig};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing::warn;
use url::Url;

#[derive(Clone, Debug, PartialEq, Eq, serde_with::DeserializeFromStr)]
pub(crate) struct OtlpEndpoint(Url);

impl FromStr for OtlpEndpoint {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        if let Ok(protocol) = std::env::var("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL") {
            ensure!(
                protocol == "grpc",
                "unsupported OTEL_EXPORTER_OTLP_TRACES_PROTOCOL={protocol:?}, expected grpc"
            );
        }

        let url = if value.contains("://") {
            Url::parse(value)
        } else {
            Url::parse(&format!("http://{value}"))
        }
        .context("invalid OTLP gRPC endpoint")?;
        ensure!(
            url.scheme() == "http" && url.host().is_some(),
            "only plaintext OTLP gRPC endpoints are supported, use host:port or http://host:port"
        );
        ensure!(
            url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
                && url.path() == "/",
            "OTLP gRPC endpoint must contain only a host and optional port"
        );
        Ok(Self(url))
    }
}

impl OtlpEndpoint {
    pub(crate) fn as_str(&self) -> &str {
        self.0.as_str().trim_end_matches('/')
    }
}

pub(crate) fn init(endpoint: Option<&OtlpEndpoint>) -> Result<Option<TraceGuard>> {
    let Some(endpoint) = endpoint else {
        return Ok(None);
    };
    let exporter = SpanExporter::builder()
        .with_tonic()
        .with_endpoint(endpoint.as_str())
        .build()
        .context("failed to build OTLP gRPC trace exporter")?;
    let resource = Resource::builder()
        .with_attributes([
            KeyValue::new("vllm.instrumenting_module_name", "vllm.llm_engine"),
            KeyValue::new("vllm.process_id", std::process::id().to_string()),
        ])
        .build();
    let provider = SdkTracerProvider::builder()
        .with_resource(resource)
        .with_batch_exporter(exporter)
        .build();
    opentelemetry::global::set_tracer_provider(provider.clone());
    warn!("OTLP exporter initialized, but the Rust frontend does not yet emit request spans");
    Ok(Some(TraceGuard(provider)))
}

/// Keep the provider alive until the command exits, while Tokio still drives gRPC.
pub(crate) struct TraceGuard(SdkTracerProvider);

impl Drop for TraceGuard {
    fn drop(&mut self) {
        // SDK shutdown drains the batch queue even when the request drain timeout is zero.
        if let Err(error) = self.0.shutdown_with_timeout(Duration::from_secs(3)) {
            warn!(%error, "failed to shut down OTLP trace exporter");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use opentelemetry::trace::Tracer;
    use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::{
        TraceService, TraceServiceServer,
    };
    use opentelemetry_proto::tonic::collector::trace::v1::{
        ExportTraceServiceRequest, ExportTraceServiceResponse,
    };
    use opentelemetry_proto::tonic::common::v1::any_value::Value;
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::{Request, Response, Status};

    use super::*;

    #[test]
    fn disabled_without_endpoint() {
        assert!(init(None).unwrap().is_none());
    }

    #[test]
    fn rejects_invalid_endpoints_and_never_downgrades_https() {
        for invalid in [
            "",
            "https://collector:4317",
            "http://",
            "host:bad",
            "host:4318/v1/traces",
        ] {
            assert!(invalid.parse::<OtlpEndpoint>().is_err(), "{invalid}");
        }
    }

    struct Collector(mpsc::UnboundedSender<ExportTraceServiceRequest>);

    #[tonic::async_trait]
    impl TraceService for Collector {
        async fn export(
            &self,
            request: Request<ExportTraceServiceRequest>,
        ) -> Result<Response<ExportTraceServiceResponse>, Status> {
            self.0.send(request.into_inner()).unwrap();
            Ok(Response::new(ExportTraceServiceResponse::default()))
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial]
    async fn shutdown_exports_buffered_span_with_frontend_resource() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = listener.local_addr().unwrap().to_string().parse().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let server = tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(TraceServiceServer::new(Collector(tx)))
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await
        });

        let guard = init(Some(&endpoint)).unwrap();
        opentelemetry::global::tracer("test").start("buffered");
        drop(guard);

        let export = rx.try_recv().expect("shutdown must drain the batch");
        let batch = &export.resource_spans[0];
        assert_eq!(batch.scope_spans[0].spans[0].name, "buffered");
        let attrs = &batch.resource.as_ref().unwrap().attributes;
        for (key, value) in [
            (
                "vllm.instrumenting_module_name",
                "vllm.llm_engine".to_string(),
            ),
            ("vllm.process_id", std::process::id().to_string()),
        ] {
            let attr = attrs.iter().find(|attr| attr.key == key).unwrap();
            assert_eq!(
                attr.value.as_ref().unwrap().value,
                Some(Value::StringValue(value))
            );
        }
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial]
    async fn shutdown_is_bounded_when_collector_never_replies() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = listener.local_addr().unwrap().to_string().parse().unwrap();
        let guard = init(Some(&endpoint)).unwrap();
        opentelemetry::global::tracer("test").start("pending");
        let start = Instant::now();
        drop(guard);
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
