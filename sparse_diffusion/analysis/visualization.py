import os

import imageio
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
try:
    from PIL import Image
except ImportError:
    Image = None

# Import circuit visualizer
try:
    from circuit_visualizer import (
        generate_nlst_dot,
        placeholders_to_dataflow,
        render_dot_to_png,
        visualize_sog_nlst_side_by_side
    )
    CIRCUIT_VISUALIZER_AVAILABLE = True
except ImportError:
    CIRCUIT_VISUALIZER_AVAILABLE = False
    print("Warning: circuit_visualizer not available, falling back to NetworkX visualization")


class Visualizer:
    def __init__(self, dataset_infos):
        self.dataset_infos = dataset_infos
        self.is_molecular = self.dataset_infos.is_molecular

    def sparse_to_dataflow(self, node_data, edge_index_data, edge_attr_data, graph_idx):
        """
        Convert sparse graph data (node_data, edge_index, edge_attr) to dataflow format
        compatible with circuit_visualizer.

        Args:
            node_data: tensor of node types (n_nodes,)
            edge_index_data: tensor of edge indices (2, n_edges)
            edge_attr_data: tensor of edge attributes (n_edges,)
            graph_idx: graph index for naming

        Returns:
            dict: dataflow dictionary compatible with circuit_visualizer
        """
        n_nodes = node_data.shape[0]

        # Create dataflow structure
        dataflow = {
            'connections': set(),
            'clock_connections': set(),
            'signals': set(),
            'all_signals': set(),
            'wire_signals': set(),
            'reg_signals': set(),
            'port_signals': set(),
            'input_signals': set(),
            'output_signals': set(),
            'internal_signals': set(),
            'operators': set(),
            'const_signals': set(),
            'bit_slices': set(),
            'pointer_nodes': set(),
            'partselect_nodes': set(),
        }

        # NLST node type mapping (24 types: 0-23)
        # Based on typical Verilog/VHDL circuit elements
        nlst_type_mapping = {
            # Input/Output ports (0-3)
            0: 'INPUT', 1: 'OUTPUT', 2: 'INOUT', 3: 'PORT',

            # Registers and sequential elements (4-7)
            4: 'DFF', 5: 'REG', 6: 'DLH', 7: 'DLL',

            # Logic gates (8-15)
            8: 'AND', 9: 'OR', 10: 'NOT', 11: 'XOR',
            12: 'NAND', 13: 'NOR', 14: 'XNOR', 15: 'BUF',

            # Complex operators (16-19)
            16: 'MUX', 17: 'CONCAT', 18: 'PARTSELECT', 19: 'POINTER',

            # Arithmetic (20-21)
            20: 'ADD', 21: 'SUB',

            # Special elements (22-23)
            22: 'CONST', 23: 'WIRE'
        }

        # SOG node type mapping (11 types: 0-10)
        # Higher-level abstract elements
        sog_type_mapping = {
            0: 'INPUT_HIGH', 1: 'OUTPUT_HIGH', 2: 'REG_HIGH',
            3: 'COMBINATIONAL', 4: 'SEQUENTIAL', 5: 'MEMORY',
            6: 'ARITHMETIC', 7: 'LOGIC_BLOCK', 8: 'INTERFACE',
            9: 'CONTROL', 10: 'SPECIAL'
        }

        # Determine if this is NLST or SOG based on number of node types in the actual data
        unique_node_types = len(set(node_data.flatten()))
        is_nlst = unique_node_types > 11  # NLST has 24 types, SOG has 11 types
        type_mapping = nlst_type_mapping if is_nlst else sog_type_mapping

        # Map node indices to signal names
        node_to_signal = {}
        for i in range(n_nodes):
            # Get node type index
            node_type_idx = int(node_data[i])

            # Get actual type name from mapping
            type_name = type_mapping.get(node_type_idx, f"UNKNOWN_{node_type_idx}")

            # Use node index as signal name (unique identifier)
            signal_name = f"N{i}"
            node_to_signal[i] = signal_name
            dataflow['all_signals'].add(signal_name)
            dataflow['signals'].add(signal_name)

            # Store type information for visualization
            type_label = f"T{node_type_idx}"
            type_display_name = type_name

            if '_node_info' not in dataflow:
                dataflow['_node_info'] = {}
            dataflow['_node_info'][signal_name] = {
                'type_label': type_label,
                'type_display_name': type_display_name,
                'type_idx': node_type_idx,
                'type_name': type_name
            }

            # Classify signals based on type name with improved logic
            type_upper = type_name.upper()
            if type_upper in ['INPUT', 'INPUT_HIGH']:
                dataflow['input_signals'].add(signal_name)
                dataflow['port_signals'].add(signal_name)
            elif type_upper in ['OUTPUT', 'OUTPUT_HIGH']:
                dataflow['output_signals'].add(signal_name)
                dataflow['port_signals'].add(signal_name)
            elif type_upper in ['INOUT', 'PORT']:
                dataflow['port_signals'].add(signal_name)
                dataflow['wire_signals'].add(signal_name)
            elif type_upper in ['DFF', 'REG', 'DLH', 'DLL', 'REG_HIGH', 'SEQUENTIAL']:
                dataflow['reg_signals'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            elif type_upper in ['AND', 'OR', 'NOT', 'XOR', 'NAND', 'NOR', 'XNOR', 'BUF',
                               'COMBINATIONAL', 'LOGIC_BLOCK', 'ARITHMETIC']:
                dataflow['operators'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            elif type_upper in ['MUX', 'CONCAT', 'ADD', 'SUB']:
                dataflow['operators'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            elif type_upper == 'PARTSELECT':
                dataflow['partselect_nodes'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            elif type_upper == 'POINTER':
                dataflow['pointer_nodes'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            elif type_upper == 'CONST':
                dataflow['const_signals'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            elif type_upper in ['MEMORY', 'INTERFACE', 'CONTROL', 'SPECIAL']:
                dataflow['operators'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)
            else:
                # Default: treat as wire
                dataflow['wire_signals'].add(signal_name)
                dataflow['internal_signals'].add(signal_name)

        # Add connections from edge_index and edge_attr
        n_edges = edge_index_data.shape[1]
        for k in range(n_edges):
            i = int(edge_index_data[0, k])
            j = int(edge_index_data[1, k])
            if i in node_to_signal and j in node_to_signal:
                src = node_to_signal[i]
                dst = node_to_signal[j]
                # Use solid style for all connections
                dataflow['connections'].add((src, dst, None, 'solid'))

        return dataflow

    def to_networkx(self, node, edge_index, edge_attr):
        """
        Convert graphs to networkx graphs
        node_list: the nodes of a batch of nodes (bs x n)
        adjacency_matrix: the adjacency_matrix of the molecule (bs x n x n)
        """
        graph = nx.Graph()

        for i in range(len(node)):
            graph.add_node(i, number=i, symbol=node[i], color_val=node[i])

        for i, edge in enumerate(edge_index.T):
            edge_type = edge_attr[i]
            graph.add_edge(edge[0], edge[1], color=edge_type, weight=3 * edge_type)

        return graph

    def visualize_non_molecule(
        self, graph, pos, path, iterations=100, node_size=100, largest_component=False
    ):
        if largest_component:
            CGs = [graph.subgraph(c) for c in nx.connected_components(graph)]
            CGs = sorted(CGs, key=lambda x: x.number_of_nodes(), reverse=True)
            graph = CGs[0]

        # Plot the graph structure with colors
        if pos is None:
            pos = nx.spring_layout(graph, iterations=iterations)

        # Set node colors based on the eigenvectors
        w, U = np.linalg.eigh(nx.normalized_laplacian_matrix(graph).toarray())
        vmin, vmax = np.min(U[:, 1]), np.max(U[:, 1])
        m = max(np.abs(vmin), vmax)
        vmin, vmax = -m, m

        plt.figure()
        nx.draw(
            graph,
            pos,
            font_size=5,
            node_size=node_size,
            with_labels=False,
            node_color=U[:, 1],
            cmap=plt.cm.coolwarm,
            vmin=vmin,
            vmax=vmax,
            edge_color="grey",
        )

        plt.tight_layout()
        plt.savefig(path)
        plt.close("all")

    def visualize(
        self, path: str, graphs: list, num_graphs_to_visualize: int, log="graph", local_rank=0
    ):
        # define path to save figures
        if not os.path.exists(path):
            os.makedirs(path)

        # visualize the final molecules
        num_graphs = max(graphs.batch) + 1
        num_graphs_to_visualize = min(num_graphs_to_visualize, num_graphs)
        print(f"Visualizing {num_graphs_to_visualize} graphs out of {num_graphs}")

        for i in range(num_graphs_to_visualize):
            file_path = os.path.join(path, "graph_{}_{}.png".format(i, local_rank))
            node_mask = graphs.batch == i
            edge_mask = graphs.batch[graphs.edge_index[0]] == i

            if self.is_molecular:
                # TODO: change graph lists to a list of PlaceHolders
                pass
            else:
                # Use circuit_visualizer for netlist visualization if available
                if CIRCUIT_VISUALIZER_AVAILABLE and not self.is_molecular:
                    try:
                        # Extract single graph data
                        node_data = graphs.node[node_mask].long()
                        edge_index_data = graphs.edge_index[:, edge_mask].long() - graphs.ptr[i]
                        edge_attr_data = graphs.edge_attr[edge_mask].long()

                        # Convert to numpy arrays
                        node_data_cpu = node_data.cpu().numpy()
                        edge_index_data_cpu = edge_index_data.cpu().numpy()
                        edge_attr_data_cpu = edge_attr_data.cpu().numpy()

                        # Convert sparse data directly to dataflow format
                        dataflow = self.sparse_to_dataflow(
                            node_data_cpu, edge_index_data_cpu, edge_attr_data_cpu, i
                        )

                        if dataflow is not None:
                            # Generate DOT and render to PNG
                            dot_content = generate_nlst_dot(dataflow, f'Generated_Netlist_{i}')
                            png_data = render_dot_to_png(dot_content)

                            if png_data is not None:
                                with open(file_path, 'wb') as f:
                                    f.write(png_data)
                                print(f"Circuit visualization saved to {file_path}")
                            else:
                                print("Failed to render circuit visualization, falling back to NetworkX")
                                # Fallback to NetworkX
                                graph = self.to_networkx(
                                    node=node_data_cpu,
                                    edge_index=edge_index_data_cpu,
                                    edge_attr=edge_attr_data_cpu,
                                )
                                self.visualize_non_molecule(graph=graph, pos=None, path=file_path)
                        else:
                            print("Failed to convert to dataflow format, falling back to NetworkX")
                            # Fallback to NetworkX
                            graph = self.to_networkx(
                                node=node_data_cpu,
                                edge_index=edge_index_data_cpu,
                                edge_attr=edge_attr_data_cpu,
                            )
                            self.visualize_non_molecule(graph=graph, pos=None, path=file_path)

                    except Exception as e:
                        print(f"Error using circuit visualizer: {e}, falling back to NetworkX")
                        # Fallback to NetworkX
                        graph = self.to_networkx(
                            node=graphs.node[node_mask].long().cpu().numpy(),
                            edge_index=(graphs.edge_index[:, edge_mask].long() - graphs.ptr[i])
                            .cpu()
                            .numpy(),
                            edge_attr=graphs.edge_attr[edge_mask].long().cpu().numpy(),
                        )
                        self.visualize_non_molecule(graph=graph, pos=None, path=file_path)
                else:
                    # Fallback to NetworkX visualization
                    graph = self.to_networkx(
                        node=graphs.node[node_mask].long().cpu().numpy(),
                        edge_index=(graphs.edge_index[:, edge_mask].long() - graphs.ptr[i])
                        .cpu()
                        .numpy(),
                        edge_attr=graphs.edge_attr[edge_mask].long().cpu().numpy(),
                    )

                    self.visualize_non_molecule(graph=graph, pos=None, path=file_path)

    def visualize_chain(self, chain_path, batch_id, chain, local_rank):
        node_list = chain.node_list
        edge_index_list = chain.edge_index_list
        edge_attr_list = chain.edge_attr_list
        batch = chain.batch
        ptr = chain.ptr

        keep_chain = int(chain.batch.max() + 1)

        for k in range(keep_chain):
            path = os.path.join(chain_path, f"netlist_{batch_id + k}_{local_rank}")
            if not os.path.exists(path):
                os.makedirs(path)

            # get the list for molecules
            if self.is_molecular:
                mols = []
                for i in range(len(node_list)):
                    node_mask = batch == k
                    edge_mask = batch[edge_index_list[i][0]] == k
                    mols.append((node_list[i][node_mask].long(),
                        edge_index_list[i][:, edge_mask].long() - ptr[k],
                        edge_attr_list[i][edge_mask].long(),
                    ))

                # find the coordinates of atoms in the final molecule
                final_molecule = mols[-1]

                save_paths = []
                num_frames = len(node_list)

                for frame in range(num_frames):
                    file_name = os.path.join(path, "fram_{}.png".format(frame))
                    save_paths.append(file_name)

            else:
                # Use circuit_visualizer for circuit chains if available
                if CIRCUIT_VISUALIZER_AVAILABLE and not self.is_molecular:
                    try:
                        dataflows = []
                        for i in range(len(node_list)):
                            node_mask = batch == k
                            edge_mask = batch[edge_index_list[i][0]] == k

                            # Extract data for this frame
                            node_data = node_list[i][node_mask].long()
                            edge_index_data = edge_index_list[i][:, edge_mask].long() - ptr[k]
                            edge_attr_data = edge_attr_list[i][edge_mask].long()

                            # Convert to numpy arrays
                            node_data_cpu = node_data.cpu().numpy()
                            edge_index_data_cpu = edge_index_data.cpu().numpy()
                            edge_attr_data_cpu = edge_attr_data.cpu().numpy()

                            # Convert sparse data to dataflow format
                            dataflow = self.sparse_to_dataflow(
                                node_data_cpu, edge_index_data_cpu, edge_attr_data_cpu, i
                            )
                            dataflows.append(dataflow)

                        save_paths = []
                        num_frames = len(node_list)

                        for frame in range(num_frames):
                            file_name = os.path.join(path, "fram_{}.png".format(frame))

                            if dataflows[frame] is not None:
                                # Generate DOT and render to PNG
                                dot_content = generate_nlst_dot(
                                    dataflows[frame],
                                    f'Generated_Netlist_frame_{frame}'
                                )
                                png_data = render_dot_to_png(dot_content)

                                if png_data is not None:
                                    with open(file_name, 'wb') as f:
                                        f.write(png_data)
                                else:
                                    print(f"Failed to render frame {frame}, falling back to NetworkX")
                                    # Fallback to NetworkX for this frame
                                    node_mask = batch == k
                                    edge_mask = batch[edge_index_list[frame][0]] == k
                                    graph = self.to_networkx(
                                        node=node_list[frame][node_mask].long().cpu().numpy(),
                                        edge_index=(
                                            edge_index_list[frame][:, edge_mask].long() - ptr[k]
                                        )
                                        .cpu()
                                        .numpy(),
                                        edge_attr=edge_attr_list[frame][edge_mask].long().cpu().numpy(),
                                    )
                                    self.visualize_non_molecule(graph=graph, pos=None, path=file_name)
                            else:
                                print(f"Failed to convert frame {frame} to dataflow, falling back to NetworkX")
                                # Fallback to NetworkX for this frame
                                node_mask = batch == k
                                edge_mask = batch[edge_index_list[frame][0]] == k
                                graph = self.to_networkx(
                                    node=node_list[frame][node_mask].long().cpu().numpy(),
                                    edge_index=(
                                        edge_index_list[frame][:, edge_mask].long() - ptr[k]
                                    )
                                    .cpu()
                                    .numpy(),
                                    edge_attr=edge_attr_list[frame][edge_mask].long().cpu().numpy(),
                                )
                                self.visualize_non_molecule(graph=graph, pos=None, path=file_name)

                            save_paths.append(file_name)

                    except Exception as e:
                        print(f"Error using circuit visualizer for chains: {e}, falling back to NetworkX")
                        # Fallback to complete NetworkX visualization
                        graphs = []
                        for i in range(len(node_list)):
                            node_mask = batch == k
                            edge_mask = batch[edge_index_list[i][0]] == k
                            graph = self.to_networkx(
                                node=node_list[i][node_mask].long().cpu().numpy(),
                                edge_index=(
                                    edge_index_list[i][:, edge_mask].long() - ptr[k]
                                )
                                .cpu()
                                .numpy(),
                                edge_attr=edge_attr_list[i][edge_mask].long().cpu().numpy(),
                            )
                            graphs.append(graph)

                        # find the coordinates of atoms in the final molecule
                        final_graph = graphs[-1]
                        final_pos = nx.spring_layout(final_graph, seed=0)

                        save_paths = []
                        num_frames = len(node_list)

                        for frame in range(num_frames):
                            file_name = os.path.join(path, "fram_{}.png".format(frame))
                            self.visualize_non_molecule(
                                graph=graphs[frame], pos=final_pos, path=file_name
                            )
                            save_paths.append(file_name)
                else:
                    # Original NetworkX visualization
                    graphs = []
                    for i in range(len(node_list)):
                        node_mask = batch == k
                        edge_mask = batch[edge_index_list[i][0]] == k
                        graph = self.to_networkx(
                            node=node_list[i][node_mask].long().cpu().numpy(),
                            edge_index=(
                                edge_index_list[i][:, edge_mask].long() - ptr[k]
                            )
                            .cpu()
                            .numpy(),
                            edge_attr=edge_attr_list[i][edge_mask].long().cpu().numpy(),
                        )
                        graphs.append(graph)

                    # find the coordinates of atoms in the final molecule
                    final_graph = graphs[-1]
                    final_pos = nx.spring_layout(final_graph, seed=0)

                    save_paths = []
                    num_frames = len(node_list)

                    for frame in range(num_frames):
                        file_name = os.path.join(path, "fram_{}.png".format(frame))
                        self.visualize_non_molecule(
                            graph=graphs[frame], pos=final_pos, path=file_name
                        )
                        save_paths.append(file_name)

            print("\r{}/{} complete".format(k + 1, keep_chain), end="", flush=True)

            # Load images and ensure they all have the same shape for GIF creation
            imgs = []
            for fn in save_paths:
                try:
                    img = imageio.v3.imread(fn)
                    imgs.append(img)
                except Exception as e:
                    print(f"Warning: Failed to load image {fn}: {e}")
                    continue

            if not imgs:
                print(f"Warning: No valid images found for GIF creation in {path}")
            else:
                # Process all images to ensure consistent format (RGB)
                processed_imgs = []
                target_height, target_width = None, None

                for i, img in enumerate(imgs):
                    if Image is not None:
                        # Convert to PIL Image to handle different formats
                        if len(img.shape) == 3:
                            if img.shape[-1] == 4:  # RGBA
                                pil_img = Image.fromarray(img, 'RGBA')
                            elif img.shape[-1] == 3:  # RGB
                                pil_img = Image.fromarray(img, 'RGB')
                            else:
                                pil_img = Image.fromarray(img)
                        else:
                            pil_img = Image.fromarray(img)

                        # Convert to RGB if needed
                        if pil_img.mode != 'RGB':
                            pil_img = pil_img.convert('RGB')

                        # Set target size from first image
                        if target_height is None:
                            target_height, target_width = pil_img.size[::-1]  # (height, width)

                        # Resize if needed
                        if pil_img.size != (target_width, target_height):
                            print(f"Warning: Image {save_paths[i]} has different size {pil_img.size}, resizing to {(target_width, target_height)}")
                            pil_img = pil_img.resize((target_width, target_height), Image.LANCZOS)

                        processed_imgs.append(np.array(pil_img))
                    else:
                        print(f"Warning: PIL not available, using original image {save_paths[i]}")
                        # Manual fallback: ensure RGB format
                        if len(img.shape) == 3 and img.shape[-1] == 4:
                            img = img[:, :, :3]  # Drop alpha channel
                        processed_imgs.append(img)

                        # Set target size from first processed image
                        if target_height is None and len(img.shape) >= 2:
                            target_height, target_width = img.shape[:2]

                gif_path = os.path.join(
                    os.path.dirname(path), "{}_{}.gif".format(path.split("/")[-1], local_rank)
                )
                processed_imgs.extend([processed_imgs[-1]] * 10)
                imageio.mimsave(gif_path, processed_imgs, subrectangles=True, duration=200)
