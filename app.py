"""Tu będzie interfejs Gradio."""
from speaker_id.model import SpeakerEncoder
from speaker_id.database import get_database
from speaker_id.identifier import SpeakerIdentifier
from speaker_id.stream import CircularAudioBuffer, process_stream_chunk

encoder = SpeakerEncoder()
identifier = SpeakerIdentifier(encoder, get_database(encoder))

# TODO: interfejs Gradio
# Użyj: identifier.identify_file(path)
#       process_stream_chunk(buffer, chunk, identifier, input_sr=sr)

if __name__ == "__main__":
    pass
