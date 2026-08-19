from __future__ import annotations

import argparse
import base64
import binascii
import json
import queue
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Type

from .audio_stream import websocket_accept_value, websocket_frame
from .engine import GenerationEngine
from .mock_backend import MockStreamingBackend


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Licon Live Talk</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0d1117;color:#e6edf3;font:15px system-ui;min-height:100vh}
main{width:min(1320px,96vw);margin:0 auto;padding:20px 0 28px}h1{font-size:22px;margin:0 0 7px}.hint{color:#8b949e;margin-bottom:14px}
input{padding:11px 12px;border-radius:9px;border:1px solid #30363d;background:#161b22;color:#fff;min-width:0}input:disabled{opacity:.55;cursor:not-allowed}
button{padding:0 20px;min-height:42px;border:0;border-radius:9px;background:#238636;color:#fff;cursor:pointer;font-weight:650}button:disabled{opacity:.5;cursor:not-allowed}.stop{background:#da3633}.secondary{background:#1f6feb}
.session-bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:12px 14px;margin:0 0 14px;border:1px solid #30363d;border-radius:12px;background:#161b22}.session-bar input[type=file]{flex:1;min-width:250px}.session-actions{display:flex;gap:9px}.compact-control{display:flex;align-items:center;gap:7px;color:#8b949e;white-space:nowrap}
.workspace{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(330px,.75fr);gap:14px;align-items:stretch}.video-column{min-width:0}.screen{background:#000;aspect-ratio:16/15;border-radius:12px;overflow:hidden;display:grid;place-items:center;border:1px solid #21262d}.screen canvas{width:100%;height:100%;object-fit:contain}
.info{margin-top:12px;padding:11px 13px;border:1px solid #30363d;border-radius:10px;background:#161b22;color:#8b949e;line-height:1.75}.info code{color:#58a6ff}.ok{color:#3fb950}.error{color:#f85149}
.chat-panel{min-height:0;border:1px solid #30363d;border-radius:12px;background:#161b22;display:grid;grid-template-rows:auto minmax(300px,1fr) auto;overflow:hidden}.chat-head{padding:14px 15px 11px;border-bottom:1px solid #30363d}.chat-title{font-size:17px;font-weight:700}.chat-log{min-height:340px;max-height:660px;overflow-y:auto;padding:16px 13px;display:flex;flex-direction:column;gap:12px;scroll-behavior:smooth}.message{display:flex;flex-direction:column;max-width:86%}.message.user{align-self:flex-end;align-items:flex-end}.bubble{padding:10px 12px;border-radius:14px;line-height:1.55;word-break:break-word}.user .bubble{background:#1f6feb;color:#fff;border-bottom-right-radius:4px}.chat-form{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:9px;padding:12px;border-top:1px solid #30363d}.chat-form input{width:100%}
@media(max-width:920px){.workspace{grid-template-columns:1fr}.chat-log{min-height:300px;max-height:460px}}@media(max-width:620px){main{width:94vw}.session-bar{align-items:stretch}.session-bar input[type=file]{min-width:100%;width:100%}.session-actions{width:100%}.session-actions button{flex:1}.compact-control{flex:1}.chat-form{grid-template-columns:minmax(0,1fr) auto}}
</style></head><body><main>
<h1>Licon Live Talk</h1>
<form id="start-form" class="session-bar"><label for="reference">Reference</label><input id="reference" type="file" accept="image/png,image/jpeg,image/webp" required><label class="compact-control">Strength <input id="strength" type="number" min="0" max="1" step="0.05" value="1.0" style="width:72px"></label><label class="compact-control">Volume <input id="volume" type="range" min="1" max="32" step="1" value="16"><span id="volume-value">16×</span></label><div class="session-actions"><button id="start" type="submit">Start</button><button id="stop" class="stop" type="button">Stop</button></div></form>
<div class="workspace"><section class="video-column"><div class="screen"><canvas id="video-stream" width="512" height="480" role="img" aria-label="Live video"></canvas></div><div class="info"><div>Local URL: <code id="access-url"></code></div><div id="status">Status: Connecting</div><div id="queue-status">Queue: 0</div><div id="audio-status">Audio: Waiting</div></div></section>
<aside class="chat-panel"><div class="chat-head"><div class="chat-title">Messages</div></div><div id="chat-log" class="chat-log" aria-live="polite"></div><form id="chat-form" class="chat-form"><input id="chat-input" maxlength="200" placeholder="Type a message" autocomplete="off" disabled required><button id="chat-send" class="secondary" type="submit" disabled>Send</button></form></aside></div>
<script>
const INITIAL_VIDEO_PROMPT='A calm, quiet close-up portrait of a girl listening attentively, with gently closed lips, a relaxed face, subtle blinking, and natural breathing.';
const startForm=document.querySelector('#start-form'),chatForm=document.querySelector('#chat-form'),chatInput=document.querySelector('#chat-input'),chatLog=document.querySelector('#chat-log'),chatSendButton=document.querySelector('#chat-send'),imageInput=document.querySelector('#reference'),strengthInput=document.querySelector('#strength'),volumeInput=document.querySelector('#volume'),volumeValue=document.querySelector('#volume-value'),stopButton=document.querySelector('#stop'),statusEl=document.querySelector('#status'),queueStatusEl=document.querySelector('#queue-status'),audioStatusEl=document.querySelector('#audio-status'),streamCanvas=document.querySelector('#video-stream'),streamContext=streamCanvas.getContext('2d',{alpha:false,desynchronized:true});
document.querySelector('#access-url').textContent=location.origin+'/';
const stateNames={idle:'Idle',queued:'Queued',preencoding:'Preparing reference',generating:'Generating',buffering:'Buffering',displaying:'Playing',stopping:'Stopping after this segment',error:'Error'};
const MEDIA_HEADER_BYTES=48,MEDIA_BASE_LEAD=0.55,MEDIA_MIN_LEAD=0.08,MEDIA_MAX_LEAD=1.50,MEDIA_VIDEO_EARLY=0.008,MEDIA_MAX_PACKET_QUEUE=8;
let mediaReconnectTimer=null,mediaSocket=null,audioCtx=null,audioMasterGain=null,audioLimiter=null,nextAudioTime=0,mediaClockOrigin=null,mediaTargetLead=MEDIA_BASE_LEAD,expectedMediaRequest=null,activeMediaRequest=null,lastMediaFrame=-1,lastMediaSampleEnd=null,lastRenderedFrame=-1,mediaResyncCount=0,mediaGeneration=0,mediaDrainTimer=null,mediaDrainRunning=false,videoPumpId=null,mediaDroppedPackets=0,mediaLateVideoDrops=0,mediaDecodeFailures=0,mediaVideoSkewMs=0,lastVideoAudioTime=null,lastStatus=null,chatBusy=false;
const scheduledAudioSources=new Set(),decodedVideoFrames=[],pendingMediaPackets=[];
function closeBitmap(bitmap){if(bitmap&&typeof bitmap.close==='function')bitmap.close()}
function clearDecodedVideoFrames(){for(const frame of decodedVideoFrames)closeBitmap(frame.bitmap);decodedVideoFrames.length=0}
function clearScheduledMedia(dropPending=true){mediaGeneration++;for(const source of scheduledAudioSources){try{source.stop()}catch(_){}}scheduledAudioSources.clear();clearDecodedVideoFrames();if(dropPending){pendingMediaPackets.length=0;if(mediaDrainTimer!==null){clearTimeout(mediaDrainTimer);mediaDrainTimer=null}}nextAudioTime=0;lastVideoAudioTime=null}
function resetMediaTimeline(countResync=false){if(countResync&&activeMediaRequest)mediaResyncCount++;clearScheduledMedia(true);mediaClockOrigin=null;mediaTargetLead=MEDIA_BASE_LEAD;lastMediaFrame=-1;lastMediaSampleEnd=null;lastRenderedFrame=-1;mediaVideoSkewMs=0}
async function armAudio(){const Ctor=window.AudioContext||window.webkitAudioContext;if(!Ctor){audioStatusEl.textContent='Audio: Web Audio is unavailable';return false}if(!audioCtx){audioCtx=new Ctor({latencyHint:'interactive'});audioMasterGain=audioCtx.createGain();audioLimiter=audioCtx.createDynamicsCompressor();audioLimiter.threshold.value=-10;audioLimiter.knee.value=12;audioLimiter.ratio.value=16;audioLimiter.attack.value=0.003;audioLimiter.release.value=0.2;audioMasterGain.connect(audioLimiter).connect(audioCtx.destination)}audioMasterGain.gain.value=Number(volumeInput.value);if(audioCtx.state!=='running')await audioCtx.resume();startVideoPump();return audioCtx.state==='running'}
function requestIdFrom(bytes,offset){let value='';for(let i=offset;i<offset+12&&bytes[i];i++)value+=String.fromCharCode(bytes[i]);return value}
function audibleContextTime(){if(!audioCtx)return 0;if(typeof audioCtx.getOutputTimestamp==='function'){const stamp=audioCtx.getOutputTimestamp();if(stamp&&Number.isFinite(stamp.contextTime)&&Number.isFinite(stamp.performanceTime)){return stamp.contextTime+(performance.now()-stamp.performanceTime)/1000}}const latency=Math.max(0,Number(audioCtx.outputLatency||audioCtx.baseLatency||0));return audioCtx.currentTime-latency}
function renderBitmap(frame){if(frame.frameIdx<=lastRenderedFrame){closeBitmap(frame.bitmap);return}if(streamCanvas.width!==frame.bitmap.width||streamCanvas.height!==frame.bitmap.height){streamCanvas.width=frame.bitmap.width;streamCanvas.height=frame.bitmap.height}streamContext.drawImage(frame.bitmap,0,0,streamCanvas.width,streamCanvas.height);lastRenderedFrame=frame.frameIdx;lastVideoAudioTime=frame.startAt;closeBitmap(frame.bitmap)}
function startVideoPump(){if(videoPumpId!==null)return;const tick=()=>{videoPumpId=requestAnimationFrame(tick);if(!audioCtx||audioCtx.state!=='running'||decodedVideoFrames.length===0)return;const audioNow=audibleContextTime();let selected=null,dropped=0;while(decodedVideoFrames.length&&decodedVideoFrames[0].startAt<=audioNow+MEDIA_VIDEO_EARLY){if(selected){closeBitmap(selected.bitmap);dropped++}selected=decodedVideoFrames.shift()}if(selected){mediaLateVideoDrops+=dropped;mediaVideoSkewMs=(audioNow-selected.startAt)*1000;renderBitmap(selected)}};videoPumpId=requestAnimationFrame(tick)}
function queueDecodedVideo(bitmap,frameIdx,startAt,token){if(token!==mediaGeneration){closeBitmap(bitmap);return}decodedVideoFrames.push({bitmap,frameIdx,startAt,token});decodedVideoFrames.sort((left,right)=>left.startAt-right.startAt||left.frameIdx-right.frameIdx)}
function hardResync(sampleStart,sampleRate){if(lastMediaFrame>=0)mediaResyncCount++;mediaTargetLead=Math.min(1.25,Math.max(MEDIA_BASE_LEAD,mediaTargetLead+0.10));clearScheduledMedia(false);mediaClockOrigin=audioCtx.currentTime+mediaTargetLead-sampleStart/sampleRate;return audioCtx.currentTime+mediaTargetLead}
async function scheduleMediaPacket(arrayBuffer){if(!(arrayBuffer instanceof ArrayBuffer)||arrayBuffer.byteLength<MEDIA_HEADER_BYTES)return;const bytes=new Uint8Array(arrayBuffer),view=new DataView(arrayBuffer);if(bytes[0]!==76||bytes[1]!==84||bytes[2]!==88||bytes[3]!==77||view.getUint16(4,true)!==1)return;const channels=view.getUint16(6,true),sampleRate=view.getUint32(8,true),blockIdx=view.getUint32(12,true),frameIdx=view.getUint32(16,true),sampleStart=Number(view.getBigUint64(20,true)),audioFrames=view.getUint32(28,true),jpegBytes=view.getUint32(32,true),requestId=requestIdFrom(bytes,36),jpegPadded=(jpegBytes+3)&~3,audioOffset=MEDIA_HEADER_BYTES+jpegPadded,expectedBytes=audioOffset+audioFrames*channels*4;if(channels>8||jpegBytes<1||arrayBuffer.byteLength!==expectedBytes||channels>0&&sampleRate<1)return;if(expectedMediaRequest&&requestId!==expectedMediaRequest)return;if(activeMediaRequest!==requestId){resetMediaTimeline(false);activeMediaRequest=requestId;mediaResyncCount=0;mediaDroppedPackets=0;mediaLateVideoDrops=0;mediaDecodeFailures=0}if(frameIdx<=lastMediaFrame)return;const sampleEnd=sampleStart+audioFrames,gap=lastMediaFrame>=0&&(frameIdx!==lastMediaFrame+1||channels>0&&lastMediaSampleEnd!==null&&sampleStart!==lastMediaSampleEnd),decodeToken=mediaGeneration;let bitmap;try{bitmap=await createImageBitmap(new Blob([new Uint8Array(arrayBuffer,MEDIA_HEADER_BYTES,jpegBytes)],{type:'image/jpeg'}))}catch(_){mediaDecodeFailures++;return}if(decodeToken!==mediaGeneration||expectedMediaRequest&&requestId!==expectedMediaRequest||activeMediaRequest!==requestId){closeBitmap(bitmap);return}if(!audioCtx||audioCtx.state!=='running'||channels===0){if(gap)mediaResyncCount++;renderBitmap({bitmap,frameIdx,startAt:0});lastMediaFrame=frameIdx;lastMediaSampleEnd=channels>0?sampleEnd:lastMediaSampleEnd;return}if(mediaClockOrigin===null)mediaClockOrigin=audioCtx.currentTime+mediaTargetLead-sampleStart/sampleRate;let startAt=mediaClockOrigin+sampleStart/sampleRate,lead=startAt-audioCtx.currentTime;if(gap||lead<MEDIA_MIN_LEAD||lead>MEDIA_MAX_LEAD)startAt=hardResync(sampleStart,sampleRate);const interleaved=new Float32Array(arrayBuffer,audioOffset,audioFrames*channels),buffer=audioCtx.createBuffer(channels,audioFrames,sampleRate);for(let channel=0;channel<channels;channel++){const target=buffer.getChannelData(channel);for(let frame=0;frame<audioFrames;frame++)target[frame]=interleaved[frame*channels+channel]}const source=audioCtx.createBufferSource();source.buffer=buffer;source.connect(audioMasterGain);scheduledAudioSources.add(source);source.onended=()=>scheduledAudioSources.delete(source);source.start(startAt);nextAudioTime=startAt+buffer.duration;queueDecodedVideo(bitmap,frameIdx,startAt,mediaGeneration);lastMediaFrame=frameIdx;lastMediaSampleEnd=sampleEnd;audioStatusEl.textContent=`Audio: Block ${blockIdx+1} · Resyncs ${mediaResyncCount} · Dropped ${mediaDroppedPackets}`}
function scheduleMediaDrain(){if(mediaDrainTimer===null&&!mediaDrainRunning)mediaDrainTimer=setTimeout(drainMediaPackets,0)}
function queueMediaPacket(arrayBuffer){pendingMediaPackets.push(arrayBuffer);if(pendingMediaPackets.length>MEDIA_MAX_PACKET_QUEUE){const newest=pendingMediaPackets.pop();mediaDroppedPackets+=pendingMediaPackets.length;pendingMediaPackets.length=0;pendingMediaPackets.push(newest)}scheduleMediaDrain()}
async function drainMediaPackets(){mediaDrainTimer=null;if(mediaDrainRunning)return;mediaDrainRunning=true;try{while(pendingMediaPackets.length){await scheduleMediaPacket(pendingMediaPackets.shift())}}finally{mediaDrainRunning=false;if(pendingMediaPackets.length)scheduleMediaDrain()}}
function connectMedia(){if(mediaReconnectTimer){clearTimeout(mediaReconnectTimer);mediaReconnectTimer=null}if(mediaSocket&&(mediaSocket.readyState===WebSocket.OPEN||mediaSocket.readyState===WebSocket.CONNECTING))return;const scheme=location.protocol==='https:'?'wss':'ws';mediaSocket=new WebSocket(`${scheme}://${location.host}/media.ws?t=${Date.now()}`);mediaSocket.binaryType='arraybuffer';mediaSocket.onopen=()=>{if(!expectedMediaRequest)audioStatusEl.textContent='Audio: Connected'};mediaSocket.onmessage=e=>queueMediaPacket(e.data);mediaSocket.onclose=()=>{mediaSocket=null;resetMediaTimeline(activeMediaRequest!==null);mediaReconnectTimer=setTimeout(connectMedia,700)};mediaSocket.onerror=()=>{try{mediaSocket.close()}catch(_){}}}
function appendChat(role,text,meta=''){const row=document.createElement('div');row.className=`message ${role}`;const bubble=document.createElement('div');bubble.className='bubble';bubble.textContent=text;row.appendChild(bubble);if(meta){const detail=document.createElement('div');detail.className='message-meta';detail.textContent=meta;row.appendChild(detail)}chatLog.appendChild(row);chatLog.scrollTop=chatLog.scrollHeight;return row}
function resetChat(){chatLog.replaceChildren()}
function setChatBusy(value){chatBusy=Boolean(value);const active=lastStatus&&['queued','generating','buffering','displaying'].includes(lastStatus.state)&&lastStatus.dialogue_enabled;chatInput.disabled=chatBusy||!active;chatSendButton.disabled=chatBusy||!active}
function renderStatus(s){lastStatus=s;const state=stateNames[s.state]||s.state||'Unknown',segment=s.segment_index===null||s.segment_index===undefined?'':` · Segment ${s.segment_index+1}`,block=s.block_idx===null||s.block_idx===undefined?'':` · Block ${s.block_idx+1}`,frames=s.frames_displayed?` · ${s.frames_displayed} frames`:'',target=s.segment_target_frames?` · Target ${s.segment_target_frames}`:'';statusEl.className=s.error?'error':'ok';statusEl.textContent=s.error?'Status: Error':`Status: ${state}${segment}${block}${frames} · ${s.fps||24} FPS${target} · Buffer ${s.buffered_blocks||0}`;queueStatusEl.textContent=`Queue: ${s.queued_prompts||0} · Source: ${s.prompt_source||'—'}`;setChatBusy(chatBusy);if(s.audio_sample_rate&&s.audio_samples_streamed)audioStatusEl.textContent=`Audio: ${(s.audio_samples_streamed/s.audio_sample_rate).toFixed(2)}s published · Resyncs ${mediaResyncCount} · Dropped ${mediaDroppedPackets} · Late frames ${mediaLateVideoDrops}`;if(s.state==='idle'&&expectedMediaRequest){expectedMediaRequest=null;activeMediaRequest=null}}
function bytesToBase64(bytes){let binary='';const chunk=32768;for(let i=0;i<bytes.length;i+=chunk)binary+=String.fromCharCode(...bytes.subarray(i,i+chunk));return btoa(binary)}
async function postJson(path,payload){const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}),data=await response.json();if(!response.ok)throw new Error(data.error||response.status);return data}
volumeInput.oninput=()=>{volumeValue.textContent=volumeInput.value+'×';if(audioMasterGain)audioMasterGain.gain.value=Number(volumeInput.value)};
let preencodeVersion=0,preencodeTimer=null;
async function queueReferencePreencode(file,version){try{const image_b64=bytesToBase64(new Uint8Array(await file.arrayBuffer()));await postJson('/api/preencode-reference',{image_b64});if(version===preencodeVersion)statusEl.textContent='Status: Reference queued'}catch(_){if(version===preencodeVersion)statusEl.textContent='Status: Reference preparation failed'}}
imageInput.onchange=()=>{if(preencodeTimer)clearTimeout(preencodeTimer);const version=++preencodeVersion,file=imageInput.files[0];if(!file)return;if(file.size>10*1024*1024){statusEl.textContent='Reference must be 10 MiB or smaller';return}preencodeTimer=setTimeout(()=>{preencodeTimer=null;queueReferencePreencode(file,version)},500)};
startForm.onsubmit=async event=>{event.preventDefault();if(preencodeTimer){clearTimeout(preencodeTimer);preencodeTimer=null}const file=imageInput.files[0];if(!file){statusEl.textContent='Choose a reference image';return}if(file.size>10*1024*1024){statusEl.textContent='Reference must be 10 MiB or smaller';return}resetMediaTimeline(false);activeMediaRequest=null;expectedMediaRequest=null;await armAudio();connectMedia();statusEl.textContent='Status: Starting';try{const image_b64=bytesToBase64(new Uint8Array(await file.arrayBuffer())),data=await postJson('/api/generate',{prompt:INITIAL_VIDEO_PROMPT,image_b64,image_strength:Number(strengthInput.value)});expectedMediaRequest=data.request_id;resetChat();audioStatusEl.textContent='Audio: Waiting for the first frame'}catch(_){expectedMediaRequest=null;statusEl.textContent='Status: Start failed'}};
chatForm.onsubmit=async event=>{event.preventDefault();const message=chatInput.value.trim();if(!message||chatBusy)return;appendChat('user',message);chatInput.value='';setChatBusy(true);try{await postJson('/api/dialogue',{message});statusEl.textContent='Status: Message queued'}catch(_){statusEl.textContent='Status: Message failed'}finally{setChatBusy(false);chatInput.focus();chatLog.scrollTop=chatLog.scrollHeight}};
stopButton.onclick=async()=>{try{await postJson('/api/stop',{});statusEl.textContent='Status: Stopping after this segment'}catch(_){statusEl.textContent='Status: Stop failed'}};
setInterval(async()=>{try{renderStatus(await (await fetch('/api/status')).json())}catch(_){statusEl.className='error';statusEl.textContent='Status: Server unavailable'}},400);
connectMedia();window.__ltxAudioDebug=()=>({websocketState:mediaSocket?mediaSocket.readyState:null,audioContextState:audioCtx?audioCtx.state:null,gain:Number(volumeInput.value),expectedRequest:expectedMediaRequest,activeRequest:activeMediaRequest,scheduledSources:scheduledAudioSources.size,queuedPackets:pendingMediaPackets.length,queuedVideo:decodedVideoFrames.length,lastFrame:lastMediaFrame,lastRenderedFrame,lastSampleEnd:lastMediaSampleEnd,audioLead:audioCtx?Math.max(0,nextAudioTime-audioCtx.currentTime):0,targetLead:mediaTargetLead,outputLatency:audioCtx?Number(audioCtx.outputLatency||audioCtx.baseLatency||0):0,videoSkewMs:mediaVideoSkewMs,resyncs:mediaResyncCount,droppedPackets:mediaDroppedPackets,lateVideoDrops:mediaLateVideoDrops,decodeFailures:mediaDecodeFailures,transport:'paired_websocket_v1',player:'audio_clock_canvas_v2'});
</script></main></body></html>"""


def make_handler(engine: GenerationEngine) -> Type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "LTXPseudoInfinite/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _json(self, payload, status=HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_audio_websocket(self) -> None:
            client_key = self.headers.get("Sec-WebSocket-Key", "")
            if self.headers.get("Upgrade", "").lower() != "websocket" or not client_key:
                self.send_error(HTTPStatus.UPGRADE_REQUIRED, "WebSocket upgrade required")
                return
            self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", websocket_accept_value(client_key))
            self.end_headers()
            self.close_connection = True
            sequence = engine.audio_hub.latest_sequence()
            try:
                while True:
                    sequence, packet = engine.audio_hub.wait_next(sequence, timeout=5.0)
                    self.connection.sendall(
                        websocket_frame(b"", opcode=0x9)
                        if packet is None
                        else websocket_frame(packet, opcode=0x2)
                    )
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                return

        def _serve_media_websocket(self) -> None:
            """Serve latest-only timestamped A/V pairs over one ordered channel."""
            client_key = self.headers.get("Sec-WebSocket-Key", "")
            if self.headers.get("Upgrade", "").lower() != "websocket" or not client_key:
                self.send_error(HTTPStatus.UPGRADE_REQUIRED, "WebSocket upgrade required")
                return
            self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", websocket_accept_value(client_key))
            self.end_headers()
            self.close_connection = True
            # Bound stale bytes already accepted by the kernel. Once sendall
            # unblocks, MediaHub returns its newest complete A/V pair instead
            # of replaying independent audio/video backlogs.
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 * 1024)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            sequence = engine.media_hub.latest_sequence()
            try:
                while True:
                    sequence, packet = engine.media_hub.wait_next(sequence, timeout=5.0)
                    self.connection.sendall(
                        websocket_frame(b"", opcode=0x9)
                        if packet is None
                        else websocket_frame(packet, opcode=0x2)
                    )
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            if path == "/":
                body = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/status":
                self._json(engine.status())
                return
            if path == "/media.ws":
                self._serve_media_websocket()
                return
            if path == "/audio.ws":
                self._serve_audio_websocket()
                return
            if path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                sequence = 0
                try:
                    while True:
                        sequence, jpeg = engine.frame_hub.wait_next(sequence)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.partition("?")[0]
            if path not in {
                "/api/generate",
                "/api/preencode-reference",
                "/api/dialogue",
                "/api/prompt",
                "/api/stop",
            }:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 14 * 1024 * 1024:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                if path == "/api/dialogue":
                    result = engine.submit_dialogue(payload.get("message", ""))
                    self._json(
                        {"accepted": True, **result},
                        HTTPStatus.OK,
                    )
                    return
                if path == "/api/prompt":
                    request_id = engine.submit_prompt(payload.get("prompt", ""))
                elif path == "/api/stop":
                    request_id = engine.stop_session()
                else:
                    encoded = payload.get("image_b64", "")
                    try:
                        image_bytes = base64.b64decode(encoded, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise ValueError("invalid reference image encoding") from exc
                    if len(image_bytes) > 10 * 1024 * 1024:
                        raise ValueError("reference image exceeds 10 MiB")
                    if path == "/api/preencode-reference":
                        request_id = engine.submit_reference_preencode(image_bytes)
                    else:
                        request_id = engine.submit(
                            payload.get("prompt", ""),
                            image_bytes,
                            payload.get("image_strength", 1.0),
                        )
                self._json(
                    {"accepted": True, "request_id": request_id, "session_id": request_id},
                    HTTPStatus.ACCEPTED,
                )
            except queue.Full:
                self._json(
                    {"accepted": False, "error": "request queue is full"},
                    HTTPStatus.TOO_MANY_REQUESTS,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(
                    {"accepted": False, "error": str(exc)},
                    HTTPStatus.BAD_REQUEST,
                )
            except RuntimeError as exc:
                self._json(
                    {"accepted": False, "error": str(exc)},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def serve(engine: GenerationEngine, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, int(port)), make_handler(engine))
    print(f"Pseudo-infinite server listening on {host}:{port}", flush=True)
    if host in {"0.0.0.0", "::"}:
        print(f"On your local computer run: ssh -N -L {port}:127.0.0.1:{port} vnet", flush=True)
        print(f"Then open locally: http://127.0.0.1:{port}/", flush=True)
    else:
        print(f"Open: http://{host}:{port}/", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        engine.close()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only pseudo-infinite framework validation")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--no-realtime-playback", action="store_true")
    args = parser.parse_args()
    backend = MockStreamingBackend()
    engine = GenerationEngine(
        backend,
        realtime_playback=not args.no_realtime_playback,
    )
    serve(engine, args.host, args.port)


if __name__ == "__main__":
    main()
