#!/usr/bin/env python
"""
Quick test script to verify the query-based fine-tuning model is set up correctly.
Tests model creation and forward pass without training.
"""
import sys
import torch

# Add parent directory to path
sys.path.insert(0, '/Users/apple/Documents/LLM-EDA/SparseDiff')

from sparse_diffusion.models.query_property_predictor import SOGFineTuningModel
from sparse_diffusion.models.conditional_transformer_model import ConditionalGraphTransformerConv
from sparse_diffusion.utils import PlaceHolder


def create_test_backbone():
    """Create a test backbone model."""
    print("Creating test backbone (ConditionalGraphTransformerConv)...")
    
    input_dims = PlaceHolder(X=24, E=2, y=1)
    condition_dims = PlaceHolder(X=11, E=2, y=1)
    output_dims = PlaceHolder(X=24, E=2, y=1)
    
    hidden_dims = {
        'dx': 256,
        'de': 64,
        'dy': 128,
        'n_head': 8,
        'dim_ffX': 256,
        'dim_ffE': 128,
        'dim_ffy': 128,
    }
    
    backbone = ConditionalGraphTransformerConv(
        n_layers=3,
        input_dims=input_dims,
        condition_dims=condition_dims,
        hidden_dims=hidden_dims,
        output_dims=output_dims,
        dropout=0.1,
        sn_hidden_dim=0,
        output_y=False,
    )
    
    print("OK - Backbone created successfully!")
    return backbone


def create_test_model(backbone):
    """Create a test fine-tuning model."""
    print("\nCreating SOGFineTuningModel...")
    
    model = SOGFineTuningModel(
        backbone=backbone,
        num_virtual_tokens=8,
        hidden_dim=256,
        edge_dim=64,
        prediction_out_dim=1,
        dropout=0.1,
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("OK - Model created successfully!")
    print("  Total parameters: {:,}".format(total_params))
    print("  Trainable parameters: {:,} ({:.2f}%)".format(
        trainable_params, 100 * trainable_params / total_params))
    
    return model


def test_forward_pass(model):
    """Test a forward pass with dummy data."""
    print("\nTesting forward pass with dummy data...")
    
    # Create dummy SOG graph data
    batch_size = 2
    num_nodes_per_graph = 10
    num_nodes = batch_size * num_nodes_per_graph
    num_edges = 20
    
    # SOG features
    X_condition = torch.randn(num_nodes, 11)  # 11 node feature types
    edge_index_sog = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr_sog = torch.randn(num_edges, 2)  # 2 edge feature types
    batch_condition = torch.repeat_interleave(torch.arange(batch_size), num_nodes_per_graph)
    
    print("  Input shapes:")
    print("    X_condition: {}".format(X_condition.shape))
    print("    edge_index_sog: {}".format(edge_index_sog.shape))
    print("    edge_attr_sog: {}".format(edge_attr_sog.shape))
    print("    batch_condition: {}".format(batch_condition.shape))
    
    # Forward pass
    try:
        with torch.no_grad():
            predictions = model(
                X_condition=X_condition,
                edge_index_sog=edge_index_sog,
                edge_attr_sog=edge_attr_sog,
                batch_condition=batch_condition,
            )
        
        print("\nOK - Forward pass successful!")
        print("  Output shape: {}".format(predictions.shape))
        print("  Output values: {}".format(predictions))
        
        expected_shape = (batch_size,)
        assert predictions.shape == expected_shape, \
            "Expected shape {}, got {}".format(expected_shape, predictions.shape)
        print("OK - Output shape is correct!")
        
        return True
    except Exception as e:
        print("FAIL - Forward pass failed with error:")
        print("  {}: {}".format(type(e).__name__, e))
        return False


def test_freezing(model):
    """Test parameter freezing."""
    print("\nTesting parameter freezing...")
    
    # Freeze backbone
    for param in model.backbone.parameters():
        param.requires_grad = False
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("OK - After freezing backbone:")
    print("  Total parameters: {:,}".format(total_params))
    print("  Trainable parameters: {:,} ({:.2f}%)".format(
        trainable_params, 100 * trainable_params / total_params))
    
    if trainable_params < total_params * 0.1:
        print("OK - Backbone successfully frozen (< 10% trainable)")
        return True
    else:
        print("WARN - More than 10% parameters are trainable")
        return False


def main():
    print("=" * 60)
    print("Query-Based Fine-Tuning Model Test")
    print("=" * 60)
    
    try:
        # Test 1: Create backbone
        backbone = create_test_backbone()
        
        # Test 2: Create fine-tuning model
        model = create_test_model(backbone)
        
        # Test 3: Test forward pass
        forward_ok = test_forward_pass(model)
        
        # Test 4: Test freezing
        freeze_ok = test_freezing(model)
        
        print("\n" + "=" * 60)
        if forward_ok and freeze_ok:
            print("OK - All tests passed!")
            print("The model is ready for training.")
        else:
            print("FAIL - Some tests failed. Please check the output above.")
        print("=" * 60)
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("FAIL - Test failed with exception:")
        print("  {}: {}".format(type(e).__name__, e))
        print("=" * 60)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
