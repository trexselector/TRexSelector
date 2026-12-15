"""
Hierarchical clustering algorithms
"""
from __future__ import annotations
import numpy
import numpy.typing
import trexselector._core.utils
import typing
__all__: list[str] = ['AVERAGE', 'CENTROID', 'COMPLETE', 'CORRELATION', 'CORRELATION_LSH_APPROX', 'CORRELATION_LSH_FILTER', 'DistanceMetric', 'EUCLIDEAN', 'LinkageMethod', 'MANHATTAN', 'MEDIAN', 'SINGLE', 'WARD', 'WPGMA', 'agglomerative_cluster', 'cut_tree', 'cut_tree_by_height']
class DistanceMetric:
    """
    Pairwise distance between the rows of the data, the objects of the agglomerative clustering:
    three exact metrics and two locality-sensitive hashing (SimHash) approximations of the
    correlation distance. The approximations fit data whose correlated rows form dense blocks.
    On chain-like data, where the correlation decays along a sequence as in an AR(1) model, they
    break the clusters, and CORRELATION with SINGLE is the choice there.

    References
    ----------
    M. S. Charikar, "Similarity estimation techniques from rounding algorithms," in Proc.
      ACM Symp. Theory Comput. (STOC), 2002, doi: 10.1145/509907.509965.
    P. Indyk and R. Motwani, "Approximate nearest neighbors: Towards removing the curse of
      dimensionality," in Proc. 30th ACM Symp. Theory Comput. (STOC), 1998, pp. 604–613,
      doi: 10.1145/276698.276876.
    P. Li, T. J. Hastie, and K. W. Church, "Very sparse random projections," in Proc. ACM
      SIGKDD Int. Conf. Knowl. Discovery Data Mining (KDD), 2006,
      doi: 10.1145/1150402.1150436.


    Members:

      EUCLIDEAN : Squared Euclidean distance of two rows, so the heights of the linkage are squared distances (metric='sqeuclidean' of SciPy). WARD, CENTROID and MEDIAN need it, and WARD also runs on CORRELATION_LSH_APPROX.

      CORRELATION : One minus the absolute value of the dot product of two rows over their norms: the correlation distance of rows that are centered. A row of zeros has the distance 1 to every row.

      MANHATTAN : Sum of the absolute differences of two rows.

      CORRELATION_LSH_FILTER : The correlation distance behind a SimHash filter: two rows whose 64-bit signatures differ in more than 14 bits get the distance 1 without a dot product.

      CORRELATION_LSH_APPROX : The correlation distance estimated from the 64-bit SimHash signatures alone, without a dot product.
    """
    CORRELATION: typing.ClassVar[DistanceMetric]  # value = <DistanceMetric.CORRELATION: 1>
    CORRELATION_LSH_APPROX: typing.ClassVar[DistanceMetric]  # value = <DistanceMetric.CORRELATION_LSH_APPROX: 4>
    CORRELATION_LSH_FILTER: typing.ClassVar[DistanceMetric]  # value = <DistanceMetric.CORRELATION_LSH_FILTER: 3>
    EUCLIDEAN: typing.ClassVar[DistanceMetric]  # value = <DistanceMetric.EUCLIDEAN: 0>
    MANHATTAN: typing.ClassVar[DistanceMetric]  # value = <DistanceMetric.MANHATTAN: 2>
    __members__: typing.ClassVar[dict[str, DistanceMetric]]  # value = {'EUCLIDEAN': <DistanceMetric.EUCLIDEAN: 0>, 'CORRELATION': <DistanceMetric.CORRELATION: 1>, 'MANHATTAN': <DistanceMetric.MANHATTAN: 2>, 'CORRELATION_LSH_FILTER': <DistanceMetric.CORRELATION_LSH_FILTER: 3>, 'CORRELATION_LSH_APPROX': <DistanceMetric.CORRELATION_LSH_APPROX: 4>}
    @typing.overload
    def __eq__(self, other: DistanceMetric) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: DistanceMetric) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LinkageMethod:
    """
    Linkage criterion of the agglomerative clustering, applied through the Lance-Williams
    update when two clusters merge.

    References
    ----------
    G. N. Lance and W. T. Williams, "A general theory of classificatory sorting strategies:
      I. Hierarchical systems," Comput. J., vol. 9, pp. 373–380, 1967,
      doi: 10.1093/comjnl/9.4.373.
    D. Müllner, "Modern hierarchical, agglomerative clustering algorithms," arXiv:1109.2378,
      2011.


    Members:

      WARD : Ward's minimum variance. Needs EUCLIDEAN or CORRELATION_LSH_APPROX.

      AVERAGE : Average linkage (UPGMA).

      COMPLETE : Complete linkage, the largest distance of two clusters.

      SINGLE : Single linkage, the smallest distance of two clusters.

      WPGMA : Weighted average linkage (WPGMA, McQuitty).

      MEDIAN : Median linkage (WPGMC). Needs EUCLIDEAN.

      CENTROID : Centroid linkage (UPGMC). Needs EUCLIDEAN.
    """
    AVERAGE: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.AVERAGE: 1>
    CENTROID: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.CENTROID: 6>
    COMPLETE: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.COMPLETE: 2>
    MEDIAN: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.MEDIAN: 5>
    SINGLE: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.SINGLE: 3>
    WARD: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.WARD: 0>
    WPGMA: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.WPGMA: 4>
    __members__: typing.ClassVar[dict[str, LinkageMethod]]  # value = {'WARD': <LinkageMethod.WARD: 0>, 'AVERAGE': <LinkageMethod.AVERAGE: 1>, 'COMPLETE': <LinkageMethod.COMPLETE: 2>, 'SINGLE': <LinkageMethod.SINGLE: 3>, 'WPGMA': <LinkageMethod.WPGMA: 4>, 'MEDIAN': <LinkageMethod.MEDIAN: 5>, 'CENTROID': <LinkageMethod.CENTROID: 6>}
    @typing.overload
    def __eq__(self, other: LinkageMethod) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: LinkageMethod) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __reduce_ex__(self, protocol):
        """
        The reduction by the route of protocol 2 or higher, which pybind11 builds an object by.
        """
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
@typing.overload
def agglomerative_cluster(data: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], method: LinkageMethod, metric: DistanceMetric = ..., use_memory_mapping: bool = False, verbose: bool = False, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
    """
    Perform hierarchical agglomerative clustering, returning a SciPy-style [N-1, 4] linkage matrix. verbose=True prints the backend's allocation line (the size of the distance matrix in RAM or in the memory-mapped file). n_threads is the thread budget of the distance loops (None: the library's default budget, utils.get_num_threads(), initially 1). The array is read without a copy and must be float64 in Fortran order. An array of another layout or type raises TypeError, and np.asfortranarray() converts it once.

    References
    ----------
    R. Sibson, "SLINK: An optimally efficient algorithm for the single-link cluster method,"
      Comput. J., vol. 16, no. 1, pp. 30–34, 1973, doi: 10.1093/comjnl/16.1.30.
    J.-P. Benzécri, "Construction d'une classification ascendante hiérarchique par la
      recherche en chaîne des voisins réciproques," Les Cahiers de l'Analyse des Données,
      vol. 7, no. 2, pp. 209–218, 1982.
    J. Juan, "Programme de classification hiérarchique par l'algorithme de la recherche en
      chaîne des voisins réciproques," Les Cahiers de l'Analyse des Données, vol. 7, no. 2,
      pp. 219–225, 1982.
    G. N. Lance and W. T. Williams, "A general theory of classificatory sorting strategies:
      I. Hierarchical systems," Comput. J., vol. 9, pp. 373–380, 1967,
      doi: 10.1093/comjnl/9.4.373.
    D. Müllner, "Modern hierarchical, agglomerative clustering algorithms," arXiv:1109.2378,
      2011.
    F. Murtagh and P. Contreras, "Algorithms for hierarchical clustering: An overview,"
      Wiley Interdiscip. Rev. Data Min. Knowl. Discov., vol. 2, no. 1, pp. 86–97, 2012,
      doi: 10.1002/widm.53.
    F. Murtagh and P. Contreras, "Algorithms for hierarchical clustering: An overview, II,"
      Wiley Interdiscip. Rev. Data Min. Knowl. Discov., vol. 7, no. 6, Art. no. e1219, 2017,
      doi: 10.1002/widm.1219.
    """
@typing.overload
def agglomerative_cluster(data: trexselector._core.utils.MemoryMappedMatrix, method: LinkageMethod, metric: DistanceMetric = ..., use_memory_mapping: bool = True, verbose: bool = False, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
    """
    The clustering of the rows of a MemoryMappedMatrix (a file opened READ_ONLY is accepted). The file is read without a copy and the distance matrix is memory-mapped as well, so use_memory_mapping=False raises ValueError.
    """
def cut_tree(linkage: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], n_objects: typing.SupportsInt | typing.SupportsIndex, n_clusters: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.int64]:
    """
    Cut a hierarchical linkage matrix of `n_objects` objects to form exactly `n_clusters` flat clusters. Returns the cluster label of each object, an integer array counted from 0. The ids and the sizes of the matrix are whole numbers, and each size is the sum of the two it merges, which also tells a wrong `n_objects`.
    """
def cut_tree_by_height(linkage: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], n_objects: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.int64]:
    """
    Cut a hierarchical linkage matrix of `n_objects` objects at a height: the merges up to the distance `height` are kept, and the ones above it are severed. `height` is on the scale of the third column of the matrix. Returns the cluster label of each object, an integer array counted from 0. The merge distances of the matrix must not decrease, its ids and sizes are whole numbers, and each size is the sum of the two it merges.
    """
AVERAGE: LinkageMethod  # value = <LinkageMethod.AVERAGE: 1>
CENTROID: LinkageMethod  # value = <LinkageMethod.CENTROID: 6>
COMPLETE: LinkageMethod  # value = <LinkageMethod.COMPLETE: 2>
CORRELATION: DistanceMetric  # value = <DistanceMetric.CORRELATION: 1>
CORRELATION_LSH_APPROX: DistanceMetric  # value = <DistanceMetric.CORRELATION_LSH_APPROX: 4>
CORRELATION_LSH_FILTER: DistanceMetric  # value = <DistanceMetric.CORRELATION_LSH_FILTER: 3>
EUCLIDEAN: DistanceMetric  # value = <DistanceMetric.EUCLIDEAN: 0>
MANHATTAN: DistanceMetric  # value = <DistanceMetric.MANHATTAN: 2>
MEDIAN: LinkageMethod  # value = <LinkageMethod.MEDIAN: 5>
SINGLE: LinkageMethod  # value = <LinkageMethod.SINGLE: 3>
WARD: LinkageMethod  # value = <LinkageMethod.WARD: 0>
WPGMA: LinkageMethod  # value = <LinkageMethod.WPGMA: 4>
