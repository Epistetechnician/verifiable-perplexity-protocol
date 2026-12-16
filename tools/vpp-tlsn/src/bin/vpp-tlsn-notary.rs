use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use futures::io::{AsyncReadExt as _, AsyncWriteExt as _};
use k256::ecdsa::SigningKey;
use tokio::net::{TcpListener, TcpStream};
use tokio_util::compat::TokioAsyncReadCompatExt;
use tracing::{error, info};

use tlsn::{
    Session,
    attestation::{
        Attestation, AttestationConfig, CryptoProvider,
        request::Request as AttestationRequest,
        signing::Secp256k1Signer,
    },
    config::verifier::VerifierConfig,
    connection::{CertBinding, ConnectionInfo, TranscriptLength},
    transcript::ContentType,
    verifier::{VerifierCommitStart, VerifierOutput},
    webpki::RootCertStore,
};

#[derive(Parser, Debug)]
#[command(name = "vpp-tlsn-notary", about = "VPP TLSNotary MPC-TLS Notary Server")]
struct Args {
    /// TCP address to bind (e.g. 127.0.0.1:7047)
    #[arg(long, default_value = "127.0.0.1:7047")]
    bind: String,

    /// Optional 32-byte hex secp256k1 signing key (or env VPP_TLSN_NOTARY_KEY_HEX).
    /// If omitted, generates a fresh random ephemeral key.
    #[arg(long)]
    key_hex: Option<String>,

    /// Optional DER-encoded CA certificate for offline/local TLS testing.
    /// Defaults to Mozilla WebPKI root certificates.
    #[arg(long)]
    ca_cert_der: Option<PathBuf>,

    /// Optional path to write the compressed secp256k1 verifying key hex.
    #[arg(long)]
    pubkey_out: Option<PathBuf>,
}

fn load_signing_key(arg_hex: Option<String>) -> Result<SigningKey> {
    let hex_opt = arg_hex.or_else(|| std::env::var("VPP_TLSN_NOTARY_KEY_HEX").ok());
    if let Some(h) = hex_opt {
        let bytes = hex::decode(h.trim()).context("invalid notary signing key hex")?;
        let key = SigningKey::from_slice(&bytes).context("invalid secp256k1 key bytes")?;
        Ok(key)
    } else {
        let mut raw = [0u8; 32];
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut raw);
        let key = SigningKey::from_slice(&raw).context("failed to build random secp256k1 key")?;
        Ok(key)
    }
}

async fn handle_client(
    socket: TcpStream,
    signing_key_bytes: Arc<[u8; 32]>,
    root_store: RootCertStore,
) -> Result<()> {
    socket.set_nodelay(true)?;
    let session = Session::new(socket.compat());
    let (driver, mut handle) = session.split();
    let driver_task = tokio::spawn(driver);

    let verifier_config = VerifierConfig::builder()
        .root_store(root_store)
        .build()?;

    let verifier = match handle.new_verifier(verifier_config)?.commit().await? {
        VerifierCommitStart::Mpc(verifier) => verifier.accept().await?.run().await?,
        VerifierCommitStart::Proxy(verifier) => {
            verifier
                .reject(Some("VPP notary requires MPC-TLS mode"))
                .await?;
            anyhow::bail!("rejected non-MPC proxy session");
        }
    };

    let (
        VerifierOutput {
            transcript_commitments,
            ..
        },
        verifier,
    ) = verifier.verify().await?.accept().await?;

    let tls_transcript = verifier.tls_transcript().clone();
    verifier.close().await?;

    let sent_len = tls_transcript
        .sent()
        .iter()
        .filter_map(|record| match record.typ {
            ContentType::ApplicationData => Some(record.ciphertext.len()),
            _ => None,
        })
        .sum::<usize>();

    let recv_len = tls_transcript
        .recv()
        .iter()
        .filter_map(|record| match record.typ {
            ContentType::ApplicationData => Some(record.ciphertext.len()),
            _ => None,
        })
        .sum::<usize>();

    handle.close();
    let mut socket = driver_task.await??;

    let mut request_bytes = Vec::new();
    socket.read_to_end(&mut request_bytes).await?;
    let request: AttestationRequest = bincode::deserialize(&request_bytes)?;

    let signer = Box::new(Secp256k1Signer::new(signing_key_bytes.as_slice())?);
    let mut provider = CryptoProvider::default();
    provider.signer.set_signer(signer);

    let mut att_config_builder = AttestationConfig::builder();
    att_config_builder
        .supported_signature_algs(Vec::from_iter(provider.signer.supported_algs()));
    let att_config = att_config_builder.build()?;

    let CertBinding::V1_2(binding) = tls_transcript.certificate_binding() else {
        anyhow::bail!("unsupported TLS certificate binding version");
    };

    let mut builder = Attestation::builder(&att_config).accept_request(request)?;
    builder
        .connection_info(ConnectionInfo {
            time: tls_transcript.time(),
            version: tls_transcript.version(),
            transcript_length: TranscriptLength {
                sent: sent_len as u32,
                received: recv_len as u32,
            },
        })
        .server_ephemeral_key(binding.server_ephemeral_key.clone())
        .transcript_commitments(transcript_commitments);

    let attestation = builder.build(&provider)?;
    let attestation_bytes = bincode::serialize(&attestation)?;
    socket.write_all(&attestation_bytes).await?;
    socket.close().await?;

    info!(
        "Issued MPC-TLS attestation (sent={} bytes, recv={} bytes)",
        sent_len, recv_len
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    let signing_key = load_signing_key(args.key_hex)?;
    let pubkey_hex = hex::encode(signing_key.verifying_key().to_encoded_point(true).as_bytes());
    let key_bytes: [u8; 32] = signing_key.to_bytes().into();
    let key_arc = Arc::new(key_bytes);

    let ca_path = args
        .ca_cert_der
        .or_else(|| std::env::var("VPP_TLSN_CA_CERT_DER").ok().map(PathBuf::from));
    let root_store = vpp_tlsn::load_root_store(ca_path.as_deref())?;

    if let Some(ref out) = args.pubkey_out {
        std::fs::write(out, &pubkey_hex)?;
    }

    let listener = TcpListener::bind(&args.bind).await?;
    println!("NOTARY_READY bind={} pubkey={}", args.bind, pubkey_hex);

    loop {
        let (socket, peer) = listener.accept().await?;
        let key_clone = Arc::clone(&key_arc);
        let store_clone = root_store.clone();
        tokio::spawn(async move {
            if let Err(err) = handle_client(socket, key_clone, store_clone).await {
                error!("notary session from {peer} failed: {err:#}");
            }
        });
    }
}
