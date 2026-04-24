"""
MMAE model components.

Modules
-------
encoders
    EncoderTUD, EncoderAtm, JointEncoder.
decoders
    JointDecoder, DecoderTUD, DecoderAtm, FullDecoder.
mmae
    Complete MMAE model.
"""

from models.mmae import MMAE
from models.encoders import EncoderTUD, EncoderAtm, JointEncoder
from models.decoders import JointDecoder, DecoderTUD, DecoderAtm, FullDecoder