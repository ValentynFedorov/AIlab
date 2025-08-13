"""
Demo script for AI Vision Sound Lab
Tests the multimodal system with sample data
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Add backend to path
sys.path.append(str(Path(__file__).parent))

from backend.inference import get_pipeline


def create_demo_data():
    """Create sample data for demonstration"""
    # Create a simple test image
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Add some colored rectangles to simulate objects
    cv2.rectangle(test_image, (50, 50), (200, 200), (255, 100, 100), -1)  # Blue rectangle
    cv2.rectangle(test_image, (300, 200), (500, 400), (100, 255, 100), -1)  # Green rectangle
    cv2.circle(test_image, (150, 350), 50, (100, 100, 255), -1)  # Red circle
    
    # Add text
    cv2.putText(test_image, "DEMO SCENE", (200, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    cv2.putText(test_image, "Multiple Objects", (200, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return test_image


def demo_vision_processing():
    """Demonstrate vision processing"""
    print("\n🔍 Vision Processing Demo")
    print("-" * 40)
    
    try:
        pipeline = get_pipeline()
        
        # Create test image
        test_image = create_demo_data()
        
        # Process with vision model
        tracked_objects, annotated_frame = pipeline.vision_model.process_frame(test_image)
        
        print(f"Detected {len(tracked_objects)} objects:")
        for obj in tracked_objects:
            print(f"  - {obj['class_name']}: {obj['confidence']:.2f}")
        
        # Get visual features
        features = pipeline.vision_model.get_visual_features(test_image)
        print(f"Extracted visual features: {features.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Vision processing failed: {e}")
        return False


def demo_text_processing():
    """Demonstrate text processing"""
    print("\n📝 Text Processing Demo")
    print("-" * 40)
    
    try:
        pipeline = get_pipeline()
        
        # Test text
        test_text = "This is a street scene with cars and people walking. The weather looks sunny and bright."
        
        # Process text
        text_results = pipeline.text_model.process_text_context(test_text)
        
        print(f"Input text: {test_text}")
        print(f"Word count: {text_results['word_count']}")
        print(f"Keywords: {', '.join(text_results['keywords'])}")
        print(f"Sentiment: {text_results['sentiment']['sentiment']} ({text_results['sentiment']['confidence']:.2f})")
        print(f"Text features shape: {text_results['features'].shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Text processing failed: {e}")
        return False


def demo_fusion():
    """Demonstrate multimodal fusion"""
    print("\n🧠 Multimodal Fusion Demo")
    print("-" * 40)
    
    try:
        pipeline = get_pipeline()
        
        # Create sample features (simulating real processing)
        vision_features = np.random.rand(80) * 0.1  # Simulate YOLO features
        audio_features = np.random.rand(1024) * 0.1  # Simulate YAMNet features
        text_features = np.random.rand(768) * 0.1    # Simulate BERT features
        
        # Perform fusion
        fusion_results = pipeline.fusion_model.fuse_features(
            vision_features, audio_features, text_features
        )
        
        print("Fusion completed!")
        print(f"Fused features shape: {fusion_results['fused_features'].shape}")
        print("Attention weights:")
        
        attention_viz = pipeline.fusion_model.get_attention_visualization(fusion_results)
        for modality, weight in zip(attention_viz['modalities'], attention_viz['weights']):
            print(f"  {modality}: {weight:.3f}")
        
        # Test scene description generation
        mock_vision_results = {'tracked_objects': [{'class_name': 'person'}, {'class_name': 'car'}]}
        mock_audio_results = {'classification': {'predictions': [{'class_name': 'Traffic noise', 'score': 0.8}]}}
        
        description = pipeline.fusion_model.generate_scene_description(
            mock_vision_results, mock_audio_results, "urban street scene"
        )
        print(f"Generated description: {description}")
        
        return True
        
    except Exception as e:
        print(f"❌ Fusion failed: {e}")
        return False


def demo_system_info():
    """Display system information"""
    print("\n🔧 System Information")
    print("-" * 40)
    
    try:
        pipeline = get_pipeline()
        system_info = pipeline.get_system_info()
        
        print("Model Status:")
        for model, status in system_info['models_loaded'].items():
            status_icon = "✅" if status else "❌"
            print(f"  {status_icon} {model.title()}")
        
        print(f"Device: {system_info['device']}")
        print(f"Vision classes: {system_info['vision_classes']}")
        print(f"Text model: {system_info['text_model']}")
        
        return True
        
    except Exception as e:
        print(f"❌ System info failed: {e}")
        return False


def main():
    """Main demo function"""
    print("🤖 AI Vision Sound Lab - Demo")
    print("=" * 50)
    
    try:
        # Test system initialization
        print("\n⚙️ Initializing system...")
        pipeline = get_pipeline()
        print("✅ System initialized successfully!")
        
        # Run demos
        results = []
        results.append(demo_system_info())
        results.append(demo_vision_processing())
        results.append(demo_text_processing())
        results.append(demo_fusion())
        
        # Summary
        print("\n📊 Demo Summary")
        print("-" * 40)
        passed = sum(results)
        total = len(results)
        
        print(f"Passed: {passed}/{total} tests")
        
        if passed == total:
            print("🎉 All demos completed successfully!")
            print("\n🚀 The system is ready for use!")
            print("Run: streamlit run frontend/app.py")
        else:
            print(f"⚠️ {total - passed} demo(s) failed")
            print("Please check the error messages above")
        
    except Exception as e:
        print(f"❌ Demo failed to initialize: {e}")
        print("\nPossible solutions:")
        print("1. Run 'python setup.py' to install dependencies")
        print("2. Check if all required packages are installed")
        print("3. Ensure you have sufficient system resources")


if __name__ == "__main__":
    main()
