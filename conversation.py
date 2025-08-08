import asyncio
import websockets
import json
import base64
import logging
import os
import ssl
import threading
import time
from flask import Flask
from flask_socketio import SocketIO, emit
from dotenv import load_dotenv
import queue

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'realtime-ai-conversation'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

class RealTimeOpenAIClient:
    """Real-time client for OpenAI Realtime API"""
    
    def __init__(self):
        self.url = "wss://api.openai.com/v1/realtime"
        # Updated to latest model version from your example
        self.model = "gpt-4o-realtime-preview-2024-12-17"
        self.api_key = os.getenv("OPENAI_API_KEY")
        
        self.ws = None
        self.is_connected = False
        self.loop = None
        self.connection_task = None
        
        # Audio processing
        self.audio_queue = queue.Queue()
        self.response_audio_buffer = b''
        
        # Session configuration matching OpenAI examples
        self.session_config = {
            "modalities": ["text", "audio"],
            "instructions": (
                "You are a helpful AI assistant. Respond naturally and conversationally. "
                "Keep responses concise but engaging. You can hear the user's voice and respond with audio."
            ),
            "voice": "alloy",
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": {
                "model": "whisper-1"
            },
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.5,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 1000
            },
            "temperature": 0.8,
            "max_response_output_tokens": 4096
        }
        
        self._shutdown_event = threading.Event()
        self.processing_thread = None
        self.listening_thread = None
        
    def start_event_loop(self):
        """Start the asyncio event loop in a separate thread"""
        def run_loop():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            try:
                logger.info("Event loop started")
                self.loop.run_forever()
            except Exception as e:
                logger.error(f"Event loop error: {e}")
            finally:
                try:
                    pending_tasks = asyncio.all_tasks(self.loop)
                    if pending_tasks:
                        for task in pending_tasks:
                            task.cancel()
                        self.loop.run_until_complete(
                            asyncio.gather(*pending_tasks, return_exceptions=True)
                        )
                except Exception as e:
                    logger.debug(f"Cleanup error: {e}")
                finally:
                    if not self.loop.is_closed():
                        self.loop.close()
                    logger.info("Event loop closed")
        
        if not self.loop or self.loop.is_closed():
            self._shutdown_event.clear()
            self.listening_thread = threading.Thread(target=run_loop, daemon=True)
            self.listening_thread.start()
            time.sleep(0.2)  # Give loop time to start
        
    def stop_event_loop(self):
        """Stop the asyncio event loop cleanly"""
        if self.loop and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self.loop.stop)
                if self.listening_thread and self.listening_thread.is_alive():
                    self.listening_thread.join(timeout=3.0)
            except Exception as e:
                logger.debug(f"Error stopping event loop: {e}")
        
    async def connect(self):
        """Connect to OpenAI Realtime API"""
        try:
            if not self.api_key:
                raise Exception("OpenAI API key not found. Please check your .env file.")
            
            logger.info(f"Connecting to OpenAI Realtime API with model: {self.model}")
            
            # Headers as shown in OpenAI examples
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "OpenAI-Beta": "realtime=v1"
            }
            
            # Connect with proper URL format
            ws_url = f"{self.url}?model={self.model}"
            
            self.ws = await websockets.connect(
                ws_url,
                # extra_headers=headers,
                ping_interval=30,
                ping_timeout=10,
                close_timeout=10
            )
            
            self.is_connected = True
            logger.info("WebSocket connection established")
            
            # Start listening for events immediately
            self.connection_task = asyncio.create_task(self.listen_for_events())
            
            # Wait a moment for connection to stabilize
            await asyncio.sleep(0.1)
            
            # Configure session
            await self.send_event({
                "type": "session.update",
                "session": self.session_config
            })
            
            logger.info("Session configuration sent")
            
            # Start audio processing
            self.start_audio_processing()
            
            # Send initial response.create to start conversation
            await self.send_event({"type": "response.create"})
            
            logger.info("Successfully connected and configured")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect: {e}")
            self.is_connected = False
            return False
    
    def start_audio_processing(self):
        """Start background thread for processing audio queue"""
        def process_audio():
            logger.info("Audio processing thread started")
            while self.is_connected and not self._shutdown_event.is_set():
                try:
                    audio_data = self.audio_queue.get(timeout=0.1)
                    if audio_data and self.is_connected and self.loop and not self.loop.is_closed():
                        future = asyncio.run_coroutine_threadsafe(
                            self.send_audio_chunk(audio_data), self.loop
                        )
                        try:
                            future.result(timeout=0.5)
                        except Exception as e:
                            logger.debug(f"Audio send error: {e}")
                            
                except queue.Empty:
                    continue
                except Exception as e:
                    if self.is_connected:
                        logger.error(f"Error processing audio: {e}")
            
            logger.info("Audio processing thread stopped")
        
        if not self.processing_thread or not self.processing_thread.is_alive():
            self.processing_thread = threading.Thread(target=process_audio, daemon=True)
            self.processing_thread.start()
    
    async def send_event(self, event):
        """Send event to OpenAI"""
        if self.ws and self.is_connected:
            try:
                message = json.dumps(event)
                await self.ws.send(message)
                logger.debug(f"Sent event: {event.get('type', 'unknown')}")
            except websockets.ConnectionClosed:
                logger.info("WebSocket closed during send")
                self.is_connected = False
            except Exception as e:
                logger.error(f"Error sending event: {e}")
    
    async def send_audio_chunk(self, audio_data):
        """Send audio chunk to OpenAI"""
        try:
            if not self.is_connected or not audio_data:
                return
                
            audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            await self.send_event({
                "type": "input_audio_buffer.append",
                "audio": audio_base64
            })
        except Exception as e:
            logger.error(f"Error sending audio chunk: {e}")
    
    async def listen_for_events(self):
        """Listen for events from OpenAI"""
        try:
            logger.info("Started listening for OpenAI events")
            async for message in self.ws:
                if not self.is_connected:
                    break
                    
                try:
                    event = json.loads(message)
                    logger.debug(f"Received event: {event.get('type', 'unknown')}")
                    
                    # Handle event immediately
                    await self.handle_event(event)
                    
                except json.JSONDecodeError as e:
                    logger.error(f"JSON decode error: {e}")
                except Exception as e:
                    logger.error(f"Error processing event: {e}")
                
        except websockets.ConnectionClosed:
            logger.info("WebSocket connection closed")
        except Exception as e:
            logger.error(f"Error in event listener: {e}")
        finally:
            self.is_connected = False
            logger.info("Event listening stopped")
    
    async def handle_event(self, event):
        """Handle events from OpenAI"""
        event_type = event.get("type")
        
        try:
            if event_type == "error":
                error_msg = event.get('error', {}).get('message', 'Unknown error')
                logger.error(f"OpenAI error: {error_msg}")
                socketio.emit('openai_error', {'message': error_msg})
                
            elif event_type == "session.created":
                logger.info("Session created")
                socketio.emit('session_ready')
                
            elif event_type == "session.updated":
                logger.info("Session updated")
                socketio.emit('session_ready')
                
            elif event_type == "input_audio_buffer.speech_started":
                logger.debug("Speech started")
                socketio.emit('user_speech_started')
                
            elif event_type == "input_audio_buffer.speech_stopped":
                logger.debug("Speech stopped")
                socketio.emit('user_speech_stopped')
                
            elif event_type == "conversation.item.input_audio_transcription.completed":
                transcript = event.get("transcript", "")
                if transcript:
                    logger.info(f"User transcript: {transcript}")
                    socketio.emit('user_transcript', {'text': transcript})
                
            elif event_type == "response.created":
                logger.debug("Response created")
                
            elif event_type == "response.output_item.added":
                logger.debug("Output item added")
                
            elif event_type == "response.content_part.added":
                logger.debug("Content part added")
                
            elif event_type == "response.audio_transcript.delta":
                # AI transcript (what AI is saying)
                transcript_delta = event.get("delta", "")
                if transcript_delta:
                    socketio.emit('text_delta', {'delta': transcript_delta})
                
            elif event_type == "response.audio.delta":
                # Stream audio response
                if "delta" in event:
                    audio_data = base64.b64decode(event["delta"])
                    self.response_audio_buffer += audio_data
                    
                    # Send chunks for low latency
                    if len(self.response_audio_buffer) >= 4096:
                        audio_base64 = base64.b64encode(self.response_audio_buffer).decode('utf-8')
                        socketio.emit('audio_chunk', {'audio': audio_base64})
                        self.response_audio_buffer = b''
                        
            elif event_type == "response.audio.done":
                # Send final audio chunk
                if self.response_audio_buffer:
                    audio_base64 = base64.b64encode(self.response_audio_buffer).decode('utf-8')
                    socketio.emit('audio_chunk', {'audio': audio_base64})
                    self.response_audio_buffer = b''
                socketio.emit('audio_response_complete')
                
            elif event_type == "response.done":
                logger.debug("Response completed")
                socketio.emit('response_complete')
                
            elif event_type == "conversation.item.created":
                logger.debug("Conversation item created")
                
            else:
                logger.debug(f"Unhandled event: {event_type}")
                
        except Exception as e:
            logger.error(f"Error handling event {event_type}: {e}")
    
    def add_audio_data(self, audio_data):
        """Add audio data to processing queue"""
        if not self.is_connected:
            return
            
        try:
            # Don't let queue get too large
            if self.audio_queue.qsize() < 10:
                self.audio_queue.put_nowait(audio_data)
            else:
                logger.warning("Audio queue full, dropping frames")
        except queue.Full:
            logger.warning("Audio queue full")
    
    async def disconnect(self):
        """Disconnect from OpenAI"""
        logger.info("Starting disconnect...")
        self.is_connected = False
        self._shutdown_event.set()
        
        # Cancel tasks
        if self.connection_task and not self.connection_task.done():
            self.connection_task.cancel()
            try:
                await self.connection_task
            except asyncio.CancelledError:
                pass
        
        # Close WebSocket
        if self.ws:
            try:
                await self.ws.close()
            except Exception as e:
                logger.debug(f"Error closing WebSocket: {e}")
        
        logger.info("Disconnected from OpenAI")
    
    def disconnect_sync(self):
        """Synchronous disconnect"""
        if self.loop and not self.loop.is_closed():
            try:
                future = asyncio.run_coroutine_threadsafe(self.disconnect(), self.loop)
                future.result(timeout=3.0)
            except Exception as e:
                logger.error(f"Error during disconnect: {e}")
        
        # Stop event loop
        self.stop_event_loop()

# Global client
openai_client = RealTimeOpenAIClient()

@app.route('/')
def index():
    return "Real-time AI Conversation Backend Running!"

@app.route('/health')
def health():
    return {'status': 'healthy', 'connected': openai_client.is_connected}

@socketio.on('connect')
def handle_connect():
    logger.info("Client connected")
    emit('backend_ready', {'status': 'ready'})

@socketio.on('disconnect')
def handle_disconnect():
    logger.info("Client disconnecting")
    if openai_client.is_connected:
        try:
            openai_client.disconnect_sync()
        except Exception as e:
            logger.error(f"Error during disconnect: {e}")

@socketio.on('start_conversation')
def handle_start_conversation():
    """Start conversation with OpenAI"""
    logger.info("Starting conversation...")
    
    def connect_async():
        try:
            # Start event loop
            openai_client.start_event_loop()
            time.sleep(0.1)  # Let loop start
            
            # Connect
            if openai_client.loop and not openai_client.loop.is_closed():
                future = asyncio.run_coroutine_threadsafe(
                    openai_client.connect(), openai_client.loop
                )
                success = future.result(timeout=15.0)
                
                if success:
                    socketio.emit('conversation_started')
                    logger.info("Conversation started successfully")
                else:
                    socketio.emit('connection_failed')
                    logger.error("Failed to connect")
            else:
                socketio.emit('connection_failed')
                logger.error("Event loop not available")
                
        except Exception as e:
            logger.error(f"Connection error: {e}")
            socketio.emit('connection_failed', {'error': str(e)})
    
    thread = threading.Thread(target=connect_async, daemon=True)
    thread.start()

@socketio.on('end_conversation')
def handle_end_conversation():
    """End conversation"""
    logger.info("Ending conversation...")
    
    try:
        openai_client.disconnect_sync()
        emit('conversation_ended')
        logger.info("Conversation ended")
    except Exception as e:
        logger.error(f"Error ending conversation: {e}")
        emit('conversation_ended', {'error': str(e)})

@socketio.on('audio_data')
def handle_audio_data(data):
    """Handle audio data from client"""
    try:
        audio_base64 = data.get('audio', '')
        if audio_base64 and openai_client.is_connected:
            audio_data = base64.b64decode(audio_base64)
            openai_client.add_audio_data(audio_data)
    except Exception as e:
        logger.error(f"Error handling audio: {e}")

if __name__ == '__main__':
    try:
        logger.info("Starting Real-time AI Conversation Backend...")
        socketio.run(
            app,
            host='0.0.0.0',
            port=5000,
            debug=False,
            use_reloader=False,
            log_output=True
        )
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        if openai_client.is_connected:
            openai_client.disconnect_sync()
    except Exception as e:
        logger.error(f"Server error: {e}")
        if openai_client.is_connected:
            openai_client.disconnect_sync()