use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;

use tlsn::{
    attestation::{
        CryptoProvider,
        presentation::{Presentation, PresentationOutput},
        signing::VerifyingKey,
    },
    verifier::ServerCertVerifier,
};

#[derive(Parser, Debug)]
#[command(
    name = "vpp-tlsn-verifier",
    about = "Offline verifier for VPP TLSNotary (.tlsn) MPC-TLS presentations"
)]
struct Args {
    /// Path to .tlsn presentation file
    #[arg(long)]
    presentation: PathBuf,

    /// Expected TLS server DNS name (e.g. api.openai.com)
    #[arg(long)]
    expected_server: String,

    /// Expected pinned notary verifying key (compressed secp256k1 hex)
    #[arg(long)]
    notary_pubkey: String,

    /// Optional DER CA cert path for local TLS testing (or env VPP_TLSN_CA_CERT_DER)
    #[arg(long)]
    ca_cert_der: Option<PathBuf>,
}

#[derive(Serialize)]
struct VerifySummary {
    verified: bool,
    server_name: String,
    notary_pubkey_hex: String,
    connection_time_unix: u64,
    sent_len: usize,
    recv_len: usize,
    recv_blake3: String,
    authorization_redacted: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let raw = std::fs::read(&args.presentation)
        .with_context(|| format!("failed to read presentation {}", args.presentation.display()))?;
    let presentation: Presentation = bincode::deserialize(&raw)
        .context("failed to deserialize TLSNotary Presentation")?;

    let VerifyingKey { data: key_data, .. } = presentation.verifying_key();
    let actual_pubkey_hex = hex::encode(key_data);
    if !actual_pubkey_hex.eq_ignore_ascii_case(args.notary_pubkey.trim()) {
        bail!(
            "notary pubkey mismatch: expected {}, got {}",
            args.notary_pubkey.trim(),
            actual_pubkey_hex
        );
    }

    let ca_path = args
        .ca_cert_der
        .or_else(|| std::env::var("VPP_TLSN_CA_CERT_DER").ok().map(PathBuf::from));
    let crypto_provider = if let Some(ref p) = ca_path {
        let store = vpp_tlsn::load_root_store(Some(p.as_path()))?;
        CryptoProvider {
            cert: ServerCertVerifier::new(&store)?,
            ..Default::default()
        }
    } else {
        CryptoProvider::default()
    };

    let PresentationOutput {
        server_name,
        connection_info,
        transcript,
        ..
    } = presentation
        .verify(&crypto_provider)
        .map_err(|e| anyhow::anyhow!("TLSNotary presentation verification failed: {e}"))?;

    let server_name = server_name
        .ok_or_else(|| anyhow::anyhow!("presentation missing server_name"))?
        .to_string();
    if server_name != args.expected_server {
        bail!(
            "server_name mismatch: expected {}, got {}",
            args.expected_server,
            server_name
        );
    }

    let partial = transcript.ok_or_else(|| anyhow::anyhow!("presentation missing transcript"))?;
    let sent_bytes = partial
        .sent_unsafe(partial.len_sent())
        .map_err(|e| anyhow::anyhow!("failed reading sent transcript: {e}"))?;
    let recv_bytes = partial
        .received_unsafe(partial.len_received())
        .map_err(|e| anyhow::anyhow!("failed reading recv transcript: {e}"))?;

    let sent_lossy = String::from_utf8_lossy(&sent_bytes);
    let authorization_redacted = !sent_lossy.contains("Bearer ");
    if !authorization_redacted {
        bail!("presentation leaked Authorization Bearer token in disclosed sent transcript");
    }

    let _time = chrono::DateTime::UNIX_EPOCH + Duration::from_secs(connection_info.time);
    let summary = VerifySummary {
        verified: true,
        server_name,
        notary_pubkey_hex: actual_pubkey_hex,
        connection_time_unix: connection_info.time,
        sent_len: sent_bytes.len(),
        recv_len: recv_bytes.len(),
        recv_blake3: blake3::hash(&recv_bytes).to_hex().to_string(),
        authorization_redacted,
    };

    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}
