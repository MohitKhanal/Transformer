"""
Module: edge_sensor.py
Architecture: Tier-2 Live Acoustic Ingestion
Description: Thread-safe hardware abstraction layer. Captures live microphone telemetry,
             applies digital signal processing, and routes to the neural inferencer without
             blocking the primary UI thread.
"""
import sounddevice as sd
import numpy as np
import threading
import time
from core.ai_engine import load_neural_brain
from scipy.signal import butter, lfilter
from scipy.signal import resample

class EdgeAcousticSensor:
    def __init__(self, sample_rate=48000, chunk_duration=3.0):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.samples_per_chunk = int(self.sample_rate * self.chunk_duration)
        
        self.is_listening = False
        self.audio_buffer = np.zeros(self.samples_per_chunk, dtype=np.float32)
        self.latest_telemetry = None
        self.latest_waveform = None
        self.thread = None
        
        # Load the untouched AI brain from Column 1
        self.brain = load_neural_brain()
        self.buffer_lock = threading.Lock()
        
    def _audio_callback(self, indata, frames, time_info, status):
        """Hardware callback function. Rolls the new audio into the circular buffer."""
        if status:
            print(f"Hardware Status: {status}")
        # Flatten the incoming chunk and append it to our sliding window
        audio_data = indata[:, 0].astype(np.float32)

        # Basic denoising filter
        audio_data = self._bandpass_filter(audio_data)

        self.audio_buffer = np.roll(self.audio_buffer, -frames)
        self.audio_buffer[-frames:] = audio_data
        
        with self.buffer_lock:
            self.audio_buffer = np.roll(self.audio_buffer, -frames)
            self.audio_buffer[-frames:] = audio_data
        

    def _inference_loop(self):
        """Background thread loop: Every 3 seconds, grab the buffer and run diagnostics."""
        while self.is_listening:
            time.sleep(self.chunk_duration)
            
            # Snapshot the current buffer to avoid mutation during processing
            current_chunk = np.copy(self.audio_buffer)
            self.latest_waveform = current_chunk
            
            # Apply bandpass filter
            current_chunk = self._bandpass_filter(current_chunk)

            # --- STRICT TRAINING NORMALIZATION ---
            current_chunk = self._normalize_audio(current_chunk)
                
            # Execute Neural Inference
            try:
                results = self.brain({"raw": current_chunk, "sampling_rate": self.sample_rate})
                probs = {res['label'].upper(): res['score'] * 100 for res in results}
                self.latest_telemetry = probs
            except Exception as e:
                self.latest_telemetry = {"ERROR": 100.0}
        with self.buffer_lock:
            current_chunk = np.copy(self.audio_buffer)
        target_sr = 16000

        num_samples = int(len(current_chunk) * target_sr / self.sample_rate)

        current_chunk = resample(current_chunk, num_samples)


    def start_sensor(self):
        """Initializes the microphone stream and inference thread."""
        if not self.is_listening:
            self.is_listening = True
            self.stream = sd.InputStream(samplerate=self.sample_rate, 
                                         channels=1, 
                                         callback=self._audio_callback)
            self.stream.start()
            
            self.thread = threading.Thread(target=self._inference_loop, daemon=True)
            self.thread.start()

    def stop_sensor(self):
        """Safely terminates hardware connections."""
        self.is_listening = False
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
    def _bandpass_filter(self, data, lowcut=20, highcut=4000, order=5):
        nyquist = 0.5 * self.sample_rate
        low = lowcut / nyquist
        high = highcut / nyquist

        b, a = butter(order, [low, high], btype='band')
        return lfilter(b, a, data)

    def _normalize_audio(self, chunk):
        # Remove DC offset
        chunk = chunk - np.mean(chunk)

        # RMS normalization
        rms = np.sqrt(np.mean(chunk**2))
        if rms > 0:
            target_rms = 0.1
            chunk = chunk * (target_rms / rms)

        # Peak normalization
        peak = np.max(np.abs(chunk))
        if peak > 0:
            chunk = chunk / peak

        return chunk.astype(np.float32)