"""
TensorFlow warnings suppression utility to clean up console output
"""

import os
import warnings
import logging


def suppress_tf_warnings():
    """
    Suppress TensorFlow warnings and deprecated function messages
    """
    # Set environment variables before importing TensorFlow
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress INFO and WARNING messages
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations warnings
    
    # Suppress specific TensorFlow warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')
    warnings.filterwarnings('ignore', category=FutureWarning, module='tensorflow')
    warnings.filterwarnings('ignore', message='.*tf.reset_default_graph.*')
    
    # Set TensorFlow logging level
    logging.getLogger('tensorflow').setLevel(logging.ERROR)
    logging.getLogger('absl').setLevel(logging.ERROR)
    
    # Try to import and configure TensorFlow if available
    try:
        import tensorflow as tf
        
        # Disable deprecated warnings
        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
        
        # For TF 2.x, disable eager execution warnings
        if hasattr(tf, 'get_logger'):
            tf.get_logger().setLevel(logging.ERROR)
            
    except ImportError:
        pass  # TensorFlow not available
        
    # Suppress other common ML library warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='torch')
    warnings.filterwarnings('ignore', category=UserWarning, module='transformers')
    warnings.filterwarnings('ignore', category=FutureWarning, module='keras')
