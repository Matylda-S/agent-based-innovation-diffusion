import networkx as nx
import matplotlib.pyplot as plt
import random
import numpy as np
import math
import os
import csv
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import scipy.stats as stats
import matplotlib.patches as mpatches
import powerlaw
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def degree_distribution(G):
    """
    Return a list of degrees for all nodes in graph G.

        Args:
            G (networkx.Graph): Input graph.

        Returns:
            list[int]: List of node degrees, one entry per node.
    """
    degrees = []
    for _, deg in G.degree():
        degrees.append(deg)
    return degrees

def degree_distribution_nodes(G):
    return dict(G.degree())


def degree_average(G):
    """
    Return the average degree of graph G.
        Args:
            G (networkx.Graph): Input graph.

        Returns:
            float: The average degree of the graph.
    
    """
    total_degree = sum(deg for _, deg in G.degree()) 
    average = total_degree / len(G)
    return average



def clust_average(G):
    """
    Return the average clustering coefficient of graph G.
        Args:
            G (networkx.Graph): Input graph.

        Returns:
            float: Average clustering coefficient.
    """
    clustering_values = nx.clustering(G).values()  
    average = sum(clustering_values) / len(G)  
    return average


def create_graph(file_name):
    """
    Create and return a NetworkX graph loaded from a file.

    Args:
        file_name (str): Name or path of the input file.

    Returns:
        networkx.Graph: The graph constructed from the file.
    """
    node=[]
    edge=[]
    file_e = open(file_name, "r")
    for line in file_e:
        node1,node2=line.strip().split(",")
        node1 = int(node1)
        node2 = int(node2)
        edge.append([node1,node2])
    file_e.close()
    G = nx.Graph()
    G.add_edges_from(edge)
    return G

def shortest_path(G,save_name):
    """
    Compute all-pairs shortest path lengths in graph G and display a histogram of their distribution.

        Args:
            G (networkx.Graph): Input graph.
            save_name (str): Filename for saving the plot

        Returns:
            None: The function displays a plot but does not return a value.
    """
    
    lengths = dict(nx.all_pairs_shortest_path_length(G))

    path_lengths = []
    for source, targets in lengths.items():
        for target, length in targets.items():
            if source != target:
                path_lengths.append(length)

    plt.figure(figsize=(6, 6))
    plt.hist(path_lengths,density=True, edgecolor='black', bins=range(1, max(path_lengths)+2), align='left')
    plt.xlabel('Shortest Path Length', fontsize=22,labelpad=5)
    plt.ylabel('Freqency', fontsize=22,labelpad=5)
    plt.tick_params(axis='both', labelsize=16)
    plt.savefig(save_name, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()

def ploting(G,name_d,name_c,log_name):
    """
    Plot histograms of node degree, clustering coefficient, and degree distribution
    in log-log scale, and save the plots to files.

        Args:
            G (networkx.Graph): Input graph.
            name_d (str): Filename for saving the degree distribution plot.
            name_c (str): Filename for saving the clustering coefficient plot.
            log_name (str): Filename for saving the log-log scale plot.

        Returns:
            None
    """
    
    degrees = degree_distribution(G)
    clustering = list(nx.clustering(G).values())
    
    #histograms
    plt.figure(figsize=(6, 6))
    plt.hist(degrees, bins=30, edgecolor='black', weights=[1/len(degrees)]*len(degrees))
    plt.xlabel('Degree',fontsize=22,labelpad=5)
    plt.ylabel('Fraction of nodes',fontsize=22,labelpad=5)
    plt.tick_params(axis='both', labelsize=16)
    plt.savefig(name_d, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()
    
    plt.figure(figsize=(6, 6))
    plt.hist(clustering, bins=25, edgecolor='black',weights=[1/len(clustering)]*len(clustering))
    plt.xlabel('Clustering Coefficient',fontsize=22,labelpad=5)
    plt.ylabel('Fraction of nodes',fontsize=22,labelpad=5)
    plt.tick_params(axis='both', labelsize=16)
    plt.savefig(name_c, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()


    degree_dict = {deg: degrees.count(deg) for deg in set(degrees)}
    x = list(degree_dict.keys())
    y = [degrees.count(d) / len(degrees) for d in x]

    #log-log scale
    plt.figure(figsize=(6, 6))
    plt.plot(x, y, marker='o', linestyle='None')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Degree',fontsize=22,labelpad=5)
    plt.ylabel('Fraction of nodes',fontsize=22,labelpad=5)
    plt.tick_params(axis='both', labelsize=16)
    plt.savefig(log_name, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()



def model_f(G,p_ind,q,p_eng,traj,time,filename):
    """ 
    Implementation of an agent-based model on a network graph.

        Args:
            G (networkx.Graph): The input graph.
            p_ind (float): The probability of independence for agents.
            q (int): The size of the influence group.
            p_eng (float): The probability of engagement.
            traj (int): The number of trajectories (how many times the simulation is repeated).
            time (int): The number of Monte Carlo steps for a single simulation trajectory.
            filename (str): The name of the result file.
            
        Returns:
                None            
    """
    T=time
    q_max=q
    p_eng_max=p_eng

    p_ind_max=p_ind
    all_trac=[]

    t=0.0

    nodes = list(G.nodes())
    N=len(nodes)

    dt=1/N


    edges = list(G.edges())
    n_x = {node: list(G.neighbors(node)) for node in G.nodes()}
    for i in range(traj):
        Sx = [-1] * N
        c=[]
        t_values = []
        t=0.0
        a_agent = sum(1 for agent in Sx if agent == 1)
        c.append(a_agent/N)
        t_values.append(int(round(t))) 
        while int(round(t))<T:
            is_t_int=False
            while not (is_t_int):
                x = random.randint(1, N)
                r1 = random.uniform(0, 1)
                if(r1<p_ind_max):
                    r2 = random.uniform(0, 1)
                    if(r2<p_eng_max):
                        Sx[x-1]=1
                    else:
                        Sx[x-1]=-1
                else:
                    kx = n_x[x]

                    if q_max<len(kx): q = random.sample(kx, q_max) 
                    else: q=kx
                    state = Sx[q[0] - 1]
                    all_q_same = all(Sx[a - 1] == state for a in q)
                    if(all_q_same): 
                        Sx[x-1]=state
                t=t+dt    
                is_t_int=math.isclose(t, round(t), abs_tol=1e-10)

            a_agent = sum(1 for agent in Sx if agent == 1)
            c.append(a_agent/N)
            t_values.append(int(round(t)))  
        all_trac.append(c)
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(t_values)
        writer.writerows(all_trac)
           

def plot_from_file(filename,name):
    """
    Plot the results of simulations, showing the median trajectory
    and quantiles with shaded areas between them.

        Args:
            filename (str): Name of the input file containing simulation results.
            name (str): Filename for saving the generated plot.

        Returns:
            None
    """

    with open(filename, 'r') as f:
        reader = csv.reader(f)
        data = list(reader)
        
    t_values = list(map(int, data[0]))
    all_trac = np.array([list(map(float, row)) for row in data[1:]])
    q05 = np.quantile(all_trac, 0.05, axis=0)
    q10 = np.quantile(all_trac, 0.10, axis=0)
    q20 = np.quantile(all_trac, 0.20, axis=0)
    q30 = np.quantile(all_trac, 0.30, axis=0)
    q40 = np.quantile(all_trac, 0.40, axis=0)
    q60 = np.quantile(all_trac, 0.60, axis=0)
    q70 = np.quantile(all_trac, 0.70, axis=0)
    q80 = np.quantile(all_trac, 0.80, axis=0)
    q90 = np.quantile(all_trac, 0.90, axis=0)
    q95 = np.quantile(all_trac, 0.95, axis=0)
    median = np.median(all_trac, axis=0)
    plt.fill_between(t_values, q05, q95, color='teal', alpha=0.25, label='$\\alpha$ = 90%')
    plt.fill_between(t_values, q10, q90, color='teal', alpha=0.35, label='$\\alpha$ = 80%')
    plt.fill_between(t_values, q20, q80, color='teal', alpha=0.45, label='$\\alpha$ = 60%')
    plt.fill_between(t_values, q30, q70, color='teal', alpha=0.6, label='$\\alpha$ = 40%')
    plt.fill_between(t_values, q40, q60, color='teal', alpha=1, label='$\\alpha$ = 20%') 
    
    plt.plot(t_values, median, color='black', label='Median')

    

    plt.xlabel('Time', fontsize=22,labelpad=5)
    plt.ylabel('c', fontsize=22,labelpad=5)
    plt.legend(fontsize=18)
    plt.ylim(0, 1)
    plt.xlim(0, len(t_values))
    plt.tick_params(axis='both', labelsize=16)
    plt.savefig(name, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()
    plt.close()


def plot_normal(filename,name):
    """
    Plot the results of simulations, showing the median trajectory and the 25th and 75th percentiles.
        
        Args:
            filename (str): Name of the input file containing simulation results.
            name (str): Filename for saving the generated plot.

        Returns:
            None
    """
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        data = list(reader)
        
    t_values = list(map(int, data[0]))
    all_trac = np.array([list(map(float, row)) for row in data[1:]]) 

    median = np.median(all_trac, axis=0)
    quantile_25 = np.quantile(all_trac, 0.25, axis=0)
    quantile_75 = np.quantile(all_trac, 0.75, axis=0) 
    plt.figure()
    plt.plot(t_values, median, label="Median", color='red')
    plt.plot(t_values, quantile_25, label="Quantile: 0.25", color='blue')
    plt.plot(t_values, quantile_75, label="Quantile: 0.75", color='green')
    

    plt.xlabel('Time', fontsize=22,labelpad=5)
    plt.ylabel('c', fontsize=22,labelpad=5)
    plt.legend(fontsize=18)
    plt.ylim(0, 1)
    plt.xlim(0, len(t_values))
    plt.tick_params(axis='both', labelsize=18)
    plt.savefig(name, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()
    plt.close()


def load_data(filename):
    """
    Load numerical data from a CSV file
        Args:
            filename (str): Path to the input CSV file.

        Returns:
            np.ndarray: A NumPy array containing the cleaned numerical data.
    """
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        data = list(reader)[1:]  


    cleaned_data = [
        list(map(float, row))
        for row in data
        if all(x.strip() != '' for x in row)
    ]
    return np.array(cleaned_data)    


def plot_medians(filenames, labels, output_file):
    """
    Plot the median trajectories from multiple simulation result files.
    Args:
        filenames (list of str): List of files containing simulation results.
        labels (list of str): List of labels corresponding to each file, used in the legend.
        output_file (str): Filename for saving the generated plot.

    Returns:
        None
    """


    for file, label in zip(filenames, labels):
        data = load_data(file)
        median = np.median(data, axis=0)
        t_values = np.arange(len(median))
        plt.plot(t_values, median, label=label)

    plt.xlabel('Time', fontsize=22,labelpad=5)
    plt.ylabel('c', fontsize=22,labelpad=5)
    plt.legend(fontsize=18)
    plt.ylim(0, 1)
    plt.xlim(0, len(t_values))
    plt.tick_params(axis='both', labelsize=16)
    plt.savefig(output_file, bbox_inches='tight', facecolor='white', dpi=300)
    plt.show()
    plt.close()     
    
 
def model_2(G,p_ind,q,p_eng,traj,time,filename, p_ind_2):
    """    
    Implementation of a modified version of an agent-based model on a network graph.

        Args:
            G (networkx.Graph): The input graph.
            p_ind (float): The probability of independence for agents.
            q (int): The size of the influence group.
            p_eng (float): The probability of engagement.
            traj (int): The number of trajectories (how many times the simulation is repeated).
            time (int): The number of Monte Carlo steps for a single simulation trajectory.
            filename (str): The name of the result file.
            p_ind_2 (float): The probability of independence for the agent with the highest degree.

        Returns:
            None  
    """
    T=time
    q_max=q
    p_eng_max=p_eng

    p_ind_max=p_ind
    p_ind_big=p_ind_2
    all_trac=[]

    t=0.0
    degrees = dict(G.degree())
    max_degree = max(degrees.values())
    nodes = list(G.nodes())
    N=len(nodes)

    dt=1/N

    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        t_valuesf = list(range(T + 1))
        writer.writerow(t_valuesf)
    edges = list(G.edges())
    p_ind_values = {}
    for node in nodes:
        if degrees[node] == max_degree:
            p_ind_values[node] = p_ind_big

        else:
            p_ind_values[node] = p_ind_max
       
    n_x = {node: list(G.neighbors(node)) for node in G.nodes()}
    for i in range(traj):
        Sx = [-1] * N
        c=[]
        t_values = []
        t=0.0
        a_agent = sum(1 for agent in Sx if agent == 1)
        c.append(a_agent/N)
        t_values.append(int(round(t))) 
        while int(round(t))<T:
            is_t_int=False
            while not (is_t_int):
                x = random.randint(1, N)
                r1 = random.uniform(0, 1)
                if(r1<p_ind_values[x]):
                    r2 = random.uniform(0, 1)
                    if(r2<p_eng_max):
                        Sx[x-1]=1
                    else:
                        Sx[x-1]=-1
                else:
                    kx = n_x[x]

                    if q_max<len(kx): q = random.sample(kx, q_max) 
                    else: q=kx
                    state = Sx[q[0] - 1]
                    all_q_same = all(Sx[a - 1] == state for a in q)
                    if(all_q_same): 
                        Sx[x-1]=state
                t=t+dt    
                is_t_int=math.isclose(t, round(t), abs_tol=1e-10)

            a_agent = sum(1 for agent in Sx if agent == 1)
            c.append(a_agent/N)
            t_values.append(int(round(t)))  
        with open(filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(c)   
        
         
def modify_colormap(cmap, lower=0.1, upper=0.9):
    """
    Create a new colormap by truncating an existing colormap to a specified range.

        Args:
            cmap (matplotlib.colors.Colormap): Original colormap to be modified.
            lower (float, optional): Lower bound of the colormap (0 = start). Defaults to 0.1.
            upper (float, optional): Upper bound of the colormap (1 = end). Defaults to 0.9.

        Returns:
            matplotlib.colors.Colormap: New colormap truncated to the specified range.
    """
    new_cmap = mcolors.ListedColormap(cmap(np.linspace(lower, upper, cmap.N)))
    return new_cmap
    

def centrallity_measurement(G):
    """    
    Visualize node centralities in a graph.

        Args:
            G (networkx.Graph): The input graph.
            
        Returns:
            None
    """
    degree_centrality = nx.degree_centrality(G)
    betweenness_centrality = nx.betweenness_centrality(G)
    closeness_centrality = nx.closeness_centrality(G)
    degree_values = np.array(list(degree_centrality.values()))
    betweenness_values = np.array(list(betweenness_centrality.values()))
    closeness_values = np.array(list(closeness_centrality.values()))


    lower=0.1
    upper=0.7
    cmap = cm.magma_r  
    cmap_modified = modify_colormap(cmap)
    norm_b = (betweenness_values - betweenness_values.min()) / (betweenness_values.max() - betweenness_values.min())
    norm_d = (degree_values - degree_values.min()) / (degree_values.max() - degree_values.min())
    norm_c = (closeness_values - closeness_values.min()) / (closeness_values.max() - closeness_values.min())
    node_colors_b = [cmap_modified(value) for value in norm_b]
    node_colors_d = [cmap_modified(value) for value in norm_d]
    node_colors_c = [cmap_modified(value) for value in norm_c]
    norm_b_real = mcolors.Normalize(vmin=betweenness_values.min(), vmax=betweenness_values.max())
    norm_d_real = mcolors.Normalize(vmin=degree_values.min(), vmax=degree_values.max())
    norm_c_real = mcolors.Normalize(vmin=closeness_values.min(), vmax=closeness_values.max())


    fig, ax = plt.subplots(figsize=(12, 6))
    sm = plt.cm.ScalarMappable(cmap=cmap_modified, norm=norm_d_real)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7,pad=0.005)
    cbar.ax.tick_params(labelsize=18)
    vmin, vmax = cbar.vmin, cbar.vmax


    # start = np.ceil(vmin / 0.01) * 0.01
    # end = np.floor(vmax / 0.01) * 0.01

    # ticks = np.arange(start, end + 0.001, 0.01)
    # cbar.set_ticks(ticks)
    pos = nx.spring_layout(G, seed=42) 

   
    nx.draw_networkx_edges(G, pos=pos, width=0.8, edge_color='black', ax=ax)
    nx.draw_networkx_nodes(G, pos=pos, node_size=50, node_color=node_colors_d, ax=ax) 
    plt.ylim(-1.1, 1.1)
    plt.axis("off")
    fig, ax = plt.subplots(figsize=(12, 6))
    sm = plt.cm.ScalarMappable(cmap=cmap_modified, norm=norm_b_real)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7,pad=0.005)
    cbar.ax.tick_params(labelsize=18)
    vmin, vmax = cbar.vmin, cbar.vmax

    # start = np.ceil(vmin / 0.01) * 0.01
    # end = np.floor(vmax / 0.01) * 0.01
    # ticks = np.arange(start, end + 0.001, 0.01)
    # cbar.set_ticks(ticks)
    nx.draw_networkx_edges(G, pos=pos, width=0.8, edge_color='black', ax=ax)
    nx.draw_networkx_nodes(G, pos=pos, node_size=50, node_color=node_colors_b, ax=ax)
    plt.ylim(-1.1, 1.1)
    plt.axis("off")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor('lightgray')
    nx.draw_networkx_edges(G, pos=pos, width=0.8, edge_color='black', ax=ax)
    nx.draw_networkx_nodes(G, pos=pos, node_size=50, node_color=node_colors_c, ax=ax)
    sm = plt.cm.ScalarMappable(cmap=cmap_modified, norm=norm_c_real)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7,pad=0.005)
    cbar.ax.tick_params(labelsize=18)
    vmin, vmax = cbar.vmin, cbar.vmax
    # start = np.ceil(vmin / 0.05) * 0.05
    # end = np.floor(vmax / 0.05) * 0.05
    # ticks = np.arange(start, end + 0.001, 0.05)
    # cbar.set_ticks(ticks)

    plt.ylim(-1.1, 1.1)
    plt.axis("off")
    plt.show()
    




def main():  
    """
    Example usage of the functions defined in this file.
    """ 
    shortest_path_results = [
        "shortest1.png",
        "shortest2.png"]
    degree_dist_results = [
        "degree1.png",
        "degree2.png"]
    clust_results = [
        "clust1.png",
        "clust2.png"]
    degree_log_log_results = [
        "log.png",
        "log2.png"] 
    model_results=[
        "result1.csv",
        "result2.csv"
    ]
    model_plots=[
        "plot1.png",
        "plot2.png"
    ]
    
    model2_results=[
        "result1m.png",
        "result2m.png"
    ]
    model2_plots=[
        "plot1m.png",
        "plot2m.png"
    ]
    file_names=["S1Anonymized.csv","S2Anonymized.csv"]
    for i,f in enumerate(file_names):
        G=create_graph(f)
        degrees = degree_distribution(G)
        centrallity_measurement(G)
        shortest_path(G,shortest_path_results[i])
        avg_path = nx.average_shortest_path_length(G)
        print("Average shortest path length:", avg_path)
        diameter = nx.diameter(G)
        print("Network diameter:", diameter)
        print("Average degree",degree_average(G))
        ploting(G,degree_dist_results[i],clust_results[i],degree_log_log_results[i])
        model_f(G,0.1,4,0.75,100,500,model_results[i])
        plot_from_file(model_results[i],model_plots[i])
        model_2(G,0.1,4,0.75,100,500,model2_results[i],0.1)
        plot_normal(model_results[i],model2_plots[i])
        
if __name__ == "__main__":
    main()
    




