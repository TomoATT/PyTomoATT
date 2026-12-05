import numpy as np
import tqdm
import pandas as pd
from .distaz import DistAZ
from .setuplog import SetupLog
from .utils import _EARTH_RADIUS_KM
from .utils.src_rec_utils import define_rec_cols, setup_rec_points_dd, \
                                 get_rec_points_types, update_position, \
                                 linear_regression as fit_linear_regression
from sklearn.metrics.pairwise import haversine_distances
import copy
from io import StringIO
from numbers import Real
import os
from urllib.parse import urlparse

pd.options.mode.chained_assignment = None  # default='warn'


_RECEIVER_COLUMNS = ("staname", "stla", "stlo", "stel")
_RECEIVER_FIELD_SCHEMAS = (
    ("rec_points", _RECEIVER_COLUMNS),
    ("rec_points_cs", ("staname1", "stla1", "stlo1", "stel1")),
    ("rec_points_cs", ("staname2", "stla2", "stlo2", "stel2")),
    ("rec_points_cr", _RECEIVER_COLUMNS),
)


class SrcRec:
    """
    I/O for source <--> receiver file

    :param fname: Path to src_rec file
    :type fname: str
    :param src_only: Whether to read only source information, defaults to False
    :type src_only: bool, optional
    """

    def __init__(self, fname: str, src_only=False) -> None:
        """ """
        self.src_only = src_only
        self.src_points = pd.DataFrame()
        self.rec_points = pd.DataFrame()
        self.rec_points_cr = pd.DataFrame()
        self.rec_points_cs = pd.DataFrame()
        self.sources = pd.DataFrame()
        self.receivers = pd.DataFrame()
        self.fnames = [fname]
        self.log = SetupLog()

    def __repr__(self):
        return f"PyTomoATT SrcRec Object: \n\
                fnames={self.fnames}, \n\
                src_only={self.src_only}, \n\
                number of sources={self.sources.shape[0]}, \n\
                number of receivers={self.receivers.shape[0]}\n\
                number of traces={self.rec_points.shape[0]+self.rec_points_cs.shape[0]+self.rec_points_cr.shape[0]}"

    @property
    def src_points(self):
        """
        Return a DataFrame of all sources

        :return: All sources
        :rtype: pandas.DataFrame

        Sources contain 8 columns:

        ================ ===================================================
        Column            Description
        ================ ===================================================
        ``origin_time``  Origin time of the source
        ``evla``         Latitude of the source
        ``evlo``         Longitude of the source
        ``evdp``         Focal depth
        ``mag``          Magnitude of the source
        ``num_rec``      Number of receivers that recorded the source
        ``event_id``     ID of the source
        ``weight``       Weight of the source applied on objective function
        ================ ===================================================
        """
        return self._src_points

    @src_points.setter
    def src_points(self, value):
        if value is None or isinstance(value, pd.DataFrame):
            self._src_points = value
            if not self._src_points.empty:
                try:
                    self._src_points = self._src_points.astype(
                        {
                            "evla": float,
                            "evlo": float,
                            "evdp": float,
                            "mag": float,
                            "num_rec": int,
                            "event_id": str,
                            "weight": float,
                        }
                    )
                except:
                    pass
            self._src_points.index.name = "src_index"
        else:
            raise TypeError("src_points should be in DataFrame")

    @property
    def rec_points(self):
        """
        Return a DataFrame of all receivers

        :return: All receivers
        :rtype: pandas.DataFrame

        Receivers contain 9 ~ 11 columns:

        Common fields
        -----------------

        ================ =====================================================
        Column            Description
        ================ =====================================================
        ``src_index``    Index of source recorded by the receiver
        ``rec_index``    Index of receivers that recorded the same source
        ``staname``      Name of the receiver
        ``stla``         Latitude of the receiver
        ``stlo``         Longitude of the receiver
        ``stel``         Elevation of the receiver
        ``phase``        Phase name
        ``tt``           Travel time of the source receiver pair
        ``weight``       Weight of the receiver applied on objective function
        ================ =====================================================

        Optional fields
        ----------------

        ================ ===========================================================================
        Column            Description
        ================ ===========================================================================
        ``netname``      Name of the network (when ``name_net_and_sta=True`` in ``SrcRec.read``)
        ``dist_deg``     Epicentral distance in deg (when ``dist_in_data=True`` in ``SrcRec.read``)
        ``dist_km``      Epicentral distance in km
        ``dist_3d_km``   Three-dimensional source--receiver distance in km
        ================ ===========================================================================

        """
        return self._rec_points

    @rec_points.setter
    def rec_points(self, value):
        if value is None or isinstance(value, pd.DataFrame):
            self._rec_points = value
        else:
            raise TypeError("rec_points should be in DataFrame")

    @property
    def rec_points_cs(self):
        """
        Return a DataFrame of all common sources

        :return: All common sources
        :rtype: pandas.DataFrame

        Common sources contain 14 columns:

        ================ =====================================================
        Column            Description
        ================ =====================================================
        ``src_index``    Index of source recorded by the receiver
        ``rec_index1``   Index of receivers that recorded the same source
        ``staname1``     Name of the receiver
        ``stla1``        Latitude of the receiver
        ``stlo1``        Longitude of the receiver
        ``stel1``        Elevation of the receiver
        ``rec_index2``   Index of the source recorded by the receiver
        ``staname2``     Name of the receiver
        ``stla2``        Latitude of the receiver
        ``stlo2``        Longitude of the receiver
        ``stel2``        Elevation of the receiver
        ``phase``        Phase name
        ``tt``           Travel time of the source receiver pair
        ``weight``       Weight of the receiver applied on objective function
        ================ =====================================================
        """
        return self._rec_points_cs
    
    @rec_points_cs.setter
    def rec_points_cs(self, value):
        if value is None or isinstance(value, pd.DataFrame):
            self._rec_points_cs = value
        else:
            raise TypeError("rec_points_cs should be in DataFrame")

    @property
    def rec_points_cr(self):
        """
        Return a DataFrame of all common receivers

        :return: All common receivers
        :rtype: pandas.DataFrame

        Common receivers contain 13 columns:

        ================ =====================================================
        Column            Description
        ================ =====================================================
        ``src_index``    Index of source recorded by the receiver
        ``rec_index``    Index of receivers that recorded the same source
        ``staname``      Name of the receiver
        ``stla``         Latitude of the receiver
        ``stlo``         Longitude of the receiver
        ``stel``         Elevation of the receiver
        ``src_index2``   Index of the source recorded by the receiver
        ``event_id2``    ID of the source
        ``evla2``        Latitude of the source
        ``evlo2``        Longitude of the source
        ``evdp2``        Focal depth
        ``phase``        Phase name
        ``tt``           Travel time of the source receiver pair
        ``weight``       Weight of the receiver applied on objective function
        ================ =====================================================
        """
        return self._rec_points_cr

    @rec_points_cr.setter
    def rec_points_cr(self, value):
        if value is None or isinstance(value, pd.DataFrame):
            self._rec_points_cr = value
        else:
            raise TypeError("rec_points_cr should be in DataFrame")

    @classmethod
    def read(
        cls,
        fname: str,
        dist_in_data=False,
        name_net_and_sta=False,
        conflicting_receiver_action="error",
        **kwargs,
    ):
        """
        Read source <--> receiver file to pandas.DataFrame

        Source indices in the file are treated as local labels and may be
        duplicated. Sources are reassigned consecutive ``src_index`` values
        from zero in file order, and all receiver records are remapped to the
        new indices using source blocks and unique event IDs.

        :param fname: Path to src_rec file
        :type fname: str
        :param dist_in_data: Whether distance is included in the src_rec file
        :type dist_in_data: bool
        :param name_net_and_sta: Whether to include network and station name in the src_rec file
        :type name_net_and_sta: bool
        :param conflicting_receiver_action: How to handle a receiver name that
            has multiple coordinates/elevations. ``"error"`` lists every
            conflicting receiver location and stops reading; ``"remove"``
            removes all observations involving those receiver names;
            ``"max_count"`` keeps the location with the highest occurrence
            count and removes observations at other locations; ``"average"``
            replaces all conflicting locations by their count-weighted mean
            location; and ``"rename"`` keeps the locations and appends ``_A``,
            ``_B``, ... to distinguish them.
        :type conflicting_receiver_action: str
        :return: class of SrcRec
        :rtype: SrcRec
        """
        valid_conflicting_receiver_actions = {
            "error",
            "remove",
            "rename",
            "max_count",
            "average",
        }
        if conflicting_receiver_action not in valid_conflicting_receiver_actions:
            raise ValueError(
                "Invalid conflicting_receiver_action: "
                f"{conflicting_receiver_action!r}. Supported actions are "
                "'error', 'remove', 'rename', 'max_count', and 'average'."
            )

        sr = cls(fname=fname, **kwargs)
        parsed_url = urlparse(str(fname))
        is_remote = (
            parsed_url.scheme in {"http", "https"}
            and bool(parsed_url.netloc)
        )
        if os.path.exists(fname):
            src_rec_data = fname
        elif is_remote:
            sr.log.SrcReclog.info("Downloading src_rec file from {}".format(fname))
            try:
                from .utils.src_rec_utils import download_src_rec_file
            except ModuleNotFoundError:
                sr.log.SrcReclog.error("Please install urllib3 first")
                return sr
            src_rec_data = download_src_rec_file(fname)
            if src_rec_data is None:
                sr.log.SrcReclog.error("Failed to download src_rec file from {}".format(fname))
                return sr
        else:
            raise FileNotFoundError(f"src_rec file not found: {fname}")

        alldf = pd.read_csv(
                src_rec_data, sep=r"\s+", header=None, comment="#", low_memory=False, dtype={12: str}
            )

        last_col_src = 12
        dd_col = 11
        source_mask = ~(
            alldf[dd_col].astype(str).str.contains("cs")
            | alldf[dd_col].astype(str).str.contains("cr")
            | pd.isna(alldf[last_col_src])
        )
        source_event_ids = alldf.loc[source_mask, last_col_src].astype(str)
        duplicated_event_ids = source_event_ids[
            source_event_ids.duplicated(keep=False)
        ].unique()
        if duplicated_event_ids.size:
            raise ValueError(
                "event_id must be unique; duplicated values: {}".format(
                    ", ".join(duplicated_event_ids)
                )
            )

        # File src_index values are not guaranteed to be unique. Assign each
        # source block a new consecutive index and propagate it to all records
        # belonging to that block before parsing the individual record types.
        block_src_index = pd.Series(np.nan, index=alldf.index)
        block_src_index.loc[source_mask] = np.arange(source_mask.sum())
        block_src_index = block_src_index.ffill()
        if block_src_index.isna().any():
            raise ValueError(
                "Receiver data found before the first source record"
            )
        alldf.loc[:, 0] = block_src_index.astype(int)

        event_id_to_src_index = dict(zip(
            source_event_ids,
            np.arange(source_mask.sum()),
        ))
        sr.src_points = alldf[source_mask]
        # add weight column if not included
        if sr.src_points.shape[1] == last_col_src + 1:
            # add another column for weight
            sr.src_points.loc[:, last_col_src + 1] = 1.0

        # src id dataframe
        sr.src_points.index = sr.src_points.iloc[:, 0]
        sr.src_points.index.name = "src_index"

        # event datetime dataframe
        datedf = sr.src_points.loc[:, 1:6]
        type_dict = {
            1: int,
            2: int,
            3: int,
            4: int,
            5: int,
            6: float,
        }
        try:
            datedf = datedf.astype(type_dict)
        except:
            sr.log.SrcReclog.error("please check the date format in the src_rec file")
            # return sr.src_points
            return sr
        dateseris = (
            datedf.astype(str)
            .apply(lambda x: ".".join(x), axis=1)
            .apply(pd.to_datetime, format="%Y.%m.%d.%H.%M.%S.%f")
        )
        dateseris.name = "origin_time"
        # event data dataframe
        src_data = sr.src_points.loc[:, 7:]
        src_data.columns = [
            "evla",
            "evlo",
            "evdp",
            "mag",
            "num_rec",
            "event_id",
            "weight",
        ]
        type_dict = {
            "evla": float,
            "evlo": float,
            "evdp": float,
            "mag": float,
            "num_rec": int,
            "event_id": str,
            "weight": float,
        }
        try:
            src_data = src_data.astype(type_dict)
        except:
            sr.log.SrcReclog.error(
                "please check the event data format in the src_rec file"
            )
            return sr.src_points

        # concat all the 3 dataframes
        sr.src_points = pd.concat([dateseris, src_data], axis=1)

        # read receiver data if not src_only
        if not sr.src_only:
            # number of columns is 8 if distance is not included
            cols, last_col = define_rec_cols(dist_in_data, name_net_and_sta)

            # extract the rows if the last_col is not NaN and the 12th column is NaN
            sr.rec_points = alldf[
                (alldf[last_col].notna()) & \
                (alldf[last_col_src].isna())
            ].reset_index(drop=True)

            # add weight column if not included
            if sr.rec_points.loc[:, last_col + 1].isna().all():
                sr.rec_points.loc[:, last_col + 1] = 1.0

            # warning if weigh value is greater than 10
            if (sr.rec_points.loc[:, last_col + 1] > 10).any():
                sr.log.SrcReclog.warning(
                    """
at least one weight value is greater than 10.
Probably your src_rec file includes distance data.
In this case, please set dist_in_data=True and read again."""
                )

            # extract only the first part of columns (cut unnecessary columns)
            sr.rec_points = sr.rec_points.loc[:, : last_col + 1]

            # define column names
            sr.rec_points.columns = cols

            sr.rec_points = sr.rec_points.astype(get_rec_points_types(dist_in_data))
            
            if name_net_and_sta:
                # concatenate network and station name with "."
                sr.rec_points["staname"] = (
                    sr.rec_points["netname"] + "." + sr.rec_points["staname"]
                )
                # drop network name column
                sr.rec_points.drop("netname", axis=1, inplace=True)
                # define src and rec list

            # read common receiver data
            last_col = 12
            sr.rec_points_cr = alldf[
                alldf[11].astype(str).str.contains("cr")
            ].reset_index(drop=True)
            if sr.rec_points_cr.shape[1] == last_col + 1:
                if not sr.rec_points_cr.empty:
                    # add another column for weight
                    sr.rec_points_cr.loc[:, last_col + 1] = 1.0
                else:
                    sr.rec_points_cr[last_col + 1] = pd.Series()
            elif sr.rec_points_cr.shape[1] not in [last_col+1, last_col+2]:
                sr.log.SrcReclog.error(
                    f"Only common receiver data with {last_col+1} or {last_col+2} columns are supported, "
                    "please check the format of common receiver data"
                )
                return sr
            # set column names and types
            cols, data_type = setup_rec_points_dd(type='cr')
            sr.rec_points_cr.columns = cols
            sr.rec_points_cr = sr.rec_points_cr.astype(data_type)
            if not sr.rec_points_cr.empty:
                mapped_src_index2 = sr.rec_points_cr["event_id2"].map(
                    event_id_to_src_index
                )
                if mapped_src_index2.isna().any():
                    missing_event_ids = sr.rec_points_cr.loc[
                        mapped_src_index2.isna(), "event_id2"
                    ].unique()
                    raise ValueError(
                        "Unknown event_id2 in common-receiver data: {}".format(
                            ", ".join(missing_event_ids)
                        )
                    )
                sr.rec_points_cr["src_index2"] = mapped_src_index2.astype(int)

            # read common source data
            sr.rec_points_cs = alldf[
                alldf[11].astype(str).str.contains("cs")
            ].reset_index(drop=True)
            if sr.rec_points_cs.shape[1] == last_col + 1:
                if not sr.rec_points_cs.empty:
                    # add another column for weight
                    sr.rec_points_cs.loc[:, last_col + 1] = 1.0
                else:
                    sr.rec_points_cs[last_col + 1] = pd.Series()
            elif sr.rec_points_cs.shape[1] not in [last_col+1, last_col+2]:
                sr.log.SrcReclog.error(
                    f"Only common source data with {last_col+1} or {last_col+2} columns are supported, "
                    "please check the format of common source data"
                )
                return sr
            # set column names and types
            cols, data_type = setup_rec_points_dd(type='cs')
            sr.rec_points_cs.columns = cols
            sr.rec_points_cs = sr.rec_points_cs.astype(data_type)

            sr._normalize_phase_labels()
            sr.update_unique_src_rec(
                conflicting_receiver_action=conflicting_receiver_action
            )
        return sr

    def write(self, fname="src_rec_file"):
        """
        Write sources and receivers to ASCII file for TomoATT

        :param fname: Path to the src_rec file, defaults to 'src_rec_file'
        :type fname: str, optional
        """
        output = StringIO()
        src_points = self.src_points
        rec_points = self.rec_points
        rec_points_cs = self.rec_points_cs
        rec_points_cr = self.rec_points_cr

        # Pre-format receiver records by source so the source loop only
        # performs dictionary lookups and writes complete string blocks.
        rec_lines_by_src = {}
        for row in zip(
            rec_points["src_index"].to_numpy(),
            rec_points["rec_index"].to_numpy(),
            rec_points["staname"].to_numpy(),
            rec_points["stla"].to_numpy(),
            rec_points["stlo"].to_numpy(),
            rec_points["stel"].to_numpy(),
            rec_points["phase"].to_numpy(),
            rec_points["tt"].to_numpy(),
            rec_points["weight"].to_numpy(),
        ):
            (
                src_index,
                rec_index,
                staname,
                stla,
                stlo,
                stel,
                phase,
                tt,
                weight,
            ) = row
            rec_lines_by_src.setdefault(src_index, []).append(
                (
                    f"{src_index:d} {rec_index:d} {staname!s:>6} "
                    f"{stla:9.4f} {stlo:9.4f} {stel:9.4f} "
                    f"{phase!s} {tt:8.4f} {weight:.4f}\n"
                )
            )
        rec_lines_by_src = {
            src_index: "".join(lines)
            for src_index, lines in rec_lines_by_src.items()
        }

        rec_cs_lines_by_src = {}
        if not rec_points_cs.empty:
            for row in zip(
                rec_points_cs["src_index"].to_numpy(),
                rec_points_cs["rec_index1"].to_numpy(),
                rec_points_cs["staname1"].to_numpy(),
                rec_points_cs["stla1"].to_numpy(),
                rec_points_cs["stlo1"].to_numpy(),
                rec_points_cs["stel1"].to_numpy(),
                rec_points_cs["rec_index2"].to_numpy(),
                rec_points_cs["staname2"].to_numpy(),
                rec_points_cs["stla2"].to_numpy(),
                rec_points_cs["stlo2"].to_numpy(),
                rec_points_cs["stel2"].to_numpy(),
                rec_points_cs["phase"].to_numpy(),
                rec_points_cs["tt"].to_numpy(),
                rec_points_cs["weight"].to_numpy(),
            ):
                (
                    src_index,
                    rec_index1,
                    staname1,
                    stla1,
                    stlo1,
                    stel1,
                    rec_index2,
                    staname2,
                    stla2,
                    stlo2,
                    stel2,
                    phase,
                    tt,
                    weight,
                ) = row
                rec_cs_lines_by_src.setdefault(src_index, []).append(
                    (
                        f"{src_index:d} {rec_index1:d} "
                        f"{staname1!s:>6} {stla1:9.4f} {stlo1:9.4f} "
                        f"{stel1:9.4f} {rec_index2:d} {staname2!s:>6} "
                        f"{stla2:9.4f} {stlo2:9.4f} {stel2:9.4f} "
                        f"{phase!s} {tt:8.4f} {weight:.4f}\n"
                    )
                )
            rec_cs_lines_by_src = {
                src_index: "".join(lines)
                for src_index, lines in rec_cs_lines_by_src.items()
            }

        rec_cr_lines_by_src = {}
        if not rec_points_cr.empty:
            for row in zip(
                rec_points_cr["src_index"].to_numpy(),
                rec_points_cr["rec_index"].to_numpy(),
                rec_points_cr["staname"].to_numpy(),
                rec_points_cr["stla"].to_numpy(),
                rec_points_cr["stlo"].to_numpy(),
                rec_points_cr["stel"].to_numpy(),
                rec_points_cr["src_index2"].to_numpy(),
                rec_points_cr["event_id2"].to_numpy(),
                rec_points_cr["evla2"].to_numpy(),
                rec_points_cr["evlo2"].to_numpy(),
                rec_points_cr["evdp2"].to_numpy(),
                rec_points_cr["phase"].to_numpy(),
                rec_points_cr["tt"].to_numpy(),
                rec_points_cr["weight"].to_numpy(),
            ):
                (
                    src_index,
                    rec_index,
                    staname,
                    stla,
                    stlo,
                    stel,
                    src_index2,
                    event_id2,
                    evla2,
                    evlo2,
                    evdp2,
                    phase,
                    tt,
                    weight,
                ) = row
                rec_cr_lines_by_src.setdefault(src_index, []).append(
                    (
                        f"{src_index:d} {rec_index:d} {staname!s:>6} "
                        f"{stla:9.4f} {stlo:9.4f} {stel:9.4f} "
                        f"{src_index2:d} {event_id2!s:>6} "
                        f"{evla2:9.4f} {evlo2:9.4f} {evdp2:9.4f} "
                        f"{phase!s} {tt:8.4f} {weight:.4f}\n"
                    )
                )
            rec_cr_lines_by_src = {
                src_index: "".join(lines)
                for src_index, lines in rec_cr_lines_by_src.items()
            }

        source_columns = [
            "origin_time",
            "evla",
            "evlo",
            "evdp",
            "mag",
            "num_rec",
            "event_id",
            "weight",
        ]
        source_rows = src_points[source_columns].itertuples(name=None)
        for row in tqdm.tqdm(
            source_rows,
            total=src_points.shape[0],
            desc="Writing src_rec file",
        ):
            (
                idx,
                origin_time,
                evla,
                evlo,
                evdp,
                mag,
                num_rec,
                event_id,
                weight,
            ) = row
            time_fields = " ".join(
                origin_time.strftime("%Y_%m_%d_%H_%M_%S.%f").split("_")
            )
            output.write(
                f"{idx:d} {time_fields} {evla:.4f} {evlo:.4f} "
                f"{evdp:.4f} {mag:.4f} {num_rec} {event_id} "
                f"{weight:.4f}\n"
            )

            if self.src_only:
                continue

            output.write(rec_lines_by_src.get(idx, ""))
            output.write(rec_cs_lines_by_src.get(idx, ""))
            output.write(rec_cr_lines_by_src.get(idx, ""))
        with open(fname, "w") as f:
            f.write(output.getvalue())

    def copy(self):
        """
        Return a copy of SrcRec object

        :return: Copy of SrcRec object
        :rtype: SrcRec
        """
        return copy.deepcopy(self)

    @staticmethod
    def _normalize_phase_value(phase):
        """Normalize known phase label variants while preserving DD suffixes."""
        if not isinstance(phase, str):
            return phase
        if "," in phase:
            base_phase, suffix = phase.split(",", 1)
            suffix = f",{suffix}"
        else:
            base_phase = phase
            suffix = ""
        phase_map = {
            "PG": "Pg",
            "PN": "Pn",
            "PB": "Pb",
            "SG": "Sg",
            "SN": "Sn",
            "SB": "Sb",
        }
        return f"{phase_map.get(base_phase, base_phase)}{suffix}"

    def _normalize_phase_labels(self):
        """Normalize phase labels in absolute and double-difference records."""
        for records in (self.rec_points, self.rec_points_cs, self.rec_points_cr):
            if not records.empty and "phase" in records:
                records.loc[:, "phase"] = records["phase"].map(
                    self._normalize_phase_value
                )
    
    def update_unique_src_rec(self, conflicting_receiver_action="error"):
        """
        Update unique sources and receivers

        The unique sources and receivers are stored 
        in ``SrcRec.sources`` and ``SrcRec.receivers`` respectively.

        :param conflicting_receiver_action: How to handle receiver names with
            multiple coordinates/elevations. ``"error"`` raises a
            :class:`ValueError` containing all conflicting locations;
            ``"remove"`` removes all observations involving those names;
            ``"max_count"`` keeps the location with the highest occurrence
            count and removes observations at other locations; ``"average"``
            replaces all conflicting locations by their count-weighted mean
            location, so that locations observed more often contribute more;
            and ``"rename"`` appends ``_A``, ``_B``, ... to each distinct
            location.
        :type conflicting_receiver_action: str
        """
        valid_actions = {"error", "remove", "rename", "max_count", "average"}
        if conflicting_receiver_action not in valid_actions:
            raise ValueError(
                "Invalid conflicting_receiver_action: "
                f"{conflicting_receiver_action!r}. Supported actions are "
                "'error', 'remove', 'rename', 'max_count', and 'average'."
            )

        # get sources
        src_col = ["event_id", "evla", "evlo", "evdp"]
        sources = self.src_points[src_col].values
        if not self.rec_points_cr.empty:
            sources= np.vstack(
                [sources, self.rec_points_cr[
                ["event_id2", "evla2", "evlo2", "evdp2"]
                ].values])
        self.sources = pd.DataFrame(
            sources, columns=src_col
        ).drop_duplicates(ignore_index=True)
        self.sources = self.sources.astype(
            {
                "evla": float,
                "evlo": float,
                "evdp": float,
            }
        )
        self.sources.index = np.arange(len(self.sources))

        # get receivers
        rec_col = ["staname", "stla", "stlo", "stel"]
        receiver_rows = self._collect_receiver_rows()
        conflicting_receiver_mask = receiver_rows.duplicated(
            subset="staname", keep=False
        )
        conflicting_receiver_names = receiver_rows.loc[
            conflicting_receiver_mask, "staname"
        ].drop_duplicates().astype(str).tolist()
        if conflicting_receiver_names:
            conflicting_receiver_details = receiver_rows.loc[
                conflicting_receiver_mask, rec_col + ["count"]
            ].sort_values(rec_col, kind="stable")
            conflict_message = (
                "Found conflicting coordinates/elevations for "
                f"{len(conflicting_receiver_names)} receiver(s):\n"
                f"{conflicting_receiver_details.to_string(index=False)}"
            )

            if conflicting_receiver_action == "error":
                self.log.SrcReclog.error(conflict_message)
                raise ValueError(conflict_message)

            if conflicting_receiver_action == "remove":
                self.log.SrcReclog.warning(
                    f"{conflict_message}\nRemoving all observations involving these receivers."
                )
                self._remove_receiver_records(conflicting_receiver_names)
                self.update_num_rec()
            elif conflicting_receiver_action == "max_count":
                keep_map = self._build_max_count_receiver_location_map(
                    receiver_rows,
                    conflicting_receiver_names,
                )
                self._remove_receiver_records_except_locations(keep_map)
                self.update_num_rec()
                kept_receivers = pd.DataFrame(
                    [
                        {
                            "staname": name,
                            "stla": latitude,
                            "stlo": longitude,
                            "stel": elevation,
                        }
                        for name, (latitude, longitude, elevation)
                        in keep_map.items()
                    ]
                ).to_string(index=False)
                self.log.SrcReclog.warning(
                    f"{conflict_message}\n"
                    "Kept max-count receiver locations and removed "
                    f"other conflicting locations:\n{kept_receivers}"
                )
            elif conflicting_receiver_action == "average":
                average_map = self._build_average_receiver_location_map(
                    receiver_rows,
                    conflicting_receiver_names,
                )
                self._set_receiver_records_location(average_map)
                self._drop_stale_distaz_columns()
                averaged_receivers = pd.DataFrame(
                    [
                        {
                            "staname": name,
                            "stla": latitude,
                            "stlo": longitude,
                            "stel": elevation,
                        }
                        for name, (latitude, longitude, elevation)
                        in average_map.items()
                    ]
                ).to_string(index=False)
                self.log.SrcReclog.warning(
                    f"{conflict_message}\n"
                    "Replaced conflicting locations by their count-weighted "
                    f"mean location:\n{averaged_receivers}"
                )
            else:
                rename_map = self._build_conflicting_receiver_rename_map(
                    receiver_rows,
                    conflicting_receiver_names,
                )
                self._rename_receiver_records(rename_map)
                renamed_receivers = ", ".join(rename_map.values())
                self.log.SrcReclog.warning(
                    f"{conflict_message}\nRenamed conflicting receiver locations as: "
                    f"{renamed_receivers}."
                )

            receiver_rows = self._collect_receiver_rows()

        self.receivers = receiver_rows.loc[:, rec_col].reset_index(drop=True)
        self.receivers = self.receivers.astype(
            {
                "stla": float,
                "stlo": float,
                "stel": float,
            }
        )
        self.receivers.index = np.arange(len(self.receivers))

    def _collect_receiver_rows(self):
        """Collect distinct receiver names and locations from all record types."""
        receiver_frames = []
        for receiver_records, field_names in self._iter_receiver_fields():
            if receiver_records.empty:
                continue
            receiver_frame = receiver_records.loc[:, field_names].copy()
            receiver_frame.columns = _RECEIVER_COLUMNS
            receiver_frames.append(receiver_frame)

        if not receiver_frames:
            return pd.DataFrame(columns=(*_RECEIVER_COLUMNS, "count"))

        return (
            pd.concat(receiver_frames, ignore_index=True)
            .groupby(list(_RECEIVER_COLUMNS), as_index=False, sort=False)
            .size()
            .rename(columns={"size": "count"})
        )

    def _iter_receiver_fields(self):
        """Yield each receiver record table and its location field names."""
        for records_attribute, field_names in _RECEIVER_FIELD_SCHEMAS:
            yield getattr(self, records_attribute), field_names

    @staticmethod
    def _build_max_count_receiver_location_map(
        receiver_rows,
        conflicting_receiver_names,
    ):
        """Map each conflicting receiver name to its highest-count location."""
        keep_map = {}
        for receiver_name in conflicting_receiver_names:
            locations = receiver_rows.loc[
                receiver_rows["staname"].astype(str) == receiver_name,
                ["stla", "stlo", "stel", "count"],
            ]
            max_count_index = locations["count"].idxmax()
            keep_location = locations.loc[max_count_index]
            keep_map[receiver_name] = (
                keep_location["stla"],
                keep_location["stlo"],
                keep_location["stel"],
            )
        return keep_map

    @staticmethod
    def _remove_receiver_records_except_location(
        receiver_records,
        name_col,
        latitude_col,
        longitude_col,
        elevation_col,
        keep_map,
    ):
        """Remove conflicting receiver records except the chosen location."""
        if receiver_records.empty:
            return
        keep = pd.Series(True, index=receiver_records.index, dtype=bool)
        receiver_names = receiver_records[name_col].astype(str)
        for receiver_name, (latitude, longitude, elevation) in keep_map.items():
            name_mask = receiver_names == receiver_name
            keep_location_mask = (
                (receiver_records[latitude_col] == latitude)
                & (receiver_records[longitude_col] == longitude)
                & (receiver_records[elevation_col] == elevation)
            )
            keep &= ~name_mask | keep_location_mask
        receiver_records.drop(index=receiver_records.index[~keep], inplace=True)
        receiver_records.reset_index(drop=True, inplace=True)

    @staticmethod
    def _build_average_receiver_location_map(
        receiver_rows,
        conflicting_receiver_names,
    ):
        """Map each conflicting receiver name to its count-weighted mean location."""
        average_map = {}
        for receiver_name in conflicting_receiver_names:
            locations = receiver_rows.loc[
                receiver_rows["staname"].astype(str) == receiver_name,
                ["stla", "stlo", "stel", "count"],
            ]
            counts = locations["count"].to_numpy(dtype=float)
            average_map[receiver_name] = (
                float(np.average(
                    locations["stla"].to_numpy(dtype=float), weights=counts
                )),
                SrcRec._weighted_mean_longitude(
                    locations["stlo"].to_numpy(dtype=float), counts
                ),
                float(np.average(
                    locations["stel"].to_numpy(dtype=float), weights=counts
                )),
            )
        return average_map

    @staticmethod
    def _weighted_mean_longitude(longitudes, weights):
        """Weighted mean of longitudes that stays correct across the dateline.

        Longitudes are unwrapped around the highest-weight longitude before
        averaging, so 179 and -179 average to 180 rather than 0. The result
        is returned in the input convention: [0, 360] if any input exceeds
        180, otherwise [-180, 180].
        """
        longitudes = np.asarray(longitudes, dtype=float)
        weights = np.asarray(weights, dtype=float)
        reference = longitudes[np.argmax(weights)]
        unwrapped = reference + (
            (longitudes - reference + 180.0) % 360.0 - 180.0
        )
        mean = float(np.average(unwrapped, weights=weights))
        lower, upper = (0.0, 360.0) if (longitudes > 180.0).any() \
            else (-180.0, 180.0)
        if mean < lower:
            mean += 360.0
        elif mean > upper:
            mean -= 360.0
        return mean

    _DISTAZ_COLUMNS = ("dist_deg", "dist_km", "dist_3d_km", "az", "baz")

    def _drop_stale_distaz_columns(self):
        """Drop distance/azimuth columns after receiver locations change.

        Methods that need them recalculate them with :meth:`calc_distaz`
        when the columns are missing.
        """
        stale_columns = [
            column for column in self._DISTAZ_COLUMNS
            if column in self.rec_points.columns
        ]
        if stale_columns:
            self.rec_points.drop(columns=stale_columns, inplace=True)
            self.log.SrcReclog.warning(
                "Receiver locations changed; dropped stale columns "
                f"{stale_columns}. They will be recalculated when needed."
            )

    @staticmethod
    def _set_receiver_location(
        receiver_records,
        name_col,
        latitude_col,
        longitude_col,
        elevation_col,
        location_map,
    ):
        """Overwrite receiver locations by name for one record column set."""
        if receiver_records.empty:
            return
        receiver_names = receiver_records[name_col].astype(str)
        for receiver_name, location in location_map.items():
            name_mask = receiver_names == receiver_name
            if not name_mask.any():
                continue
            for column, value in zip(
                (latitude_col, longitude_col, elevation_col), location
            ):
                receiver_records.loc[name_mask, column] = value

    def _set_receiver_records_location(self, location_map):
        """Apply one location per receiver name to all record types."""
        for receiver_records, field_names in self._iter_receiver_fields():
            self._set_receiver_location(
                receiver_records,
                *field_names,
                location_map,
            )

    def _remove_receiver_records_except_locations(self, keep_map):
        """Remove non-max-count receiver locations from all record types."""
        for receiver_records, field_names in self._iter_receiver_fields():
            self._remove_receiver_records_except_location(
                receiver_records,
                *field_names,
                keep_map,
            )

    @staticmethod
    def _receiver_alphabetic_suffix(index):
        """Convert a zero-based index to A, B, ..., Z, AA, AB, ... ."""
        suffix = ""
        index += 1
        while index:
            index, remainder = divmod(index - 1, 26)
            suffix = chr(ord("A") + remainder) + suffix
        return suffix

    def _build_conflicting_receiver_rename_map(
        self,
        receiver_rows,
        conflicting_receiver_names,
    ):
        """Map each conflicting name/location tuple to a unique suffixed name."""
        rename_map = {}
        used_names = set(receiver_rows["staname"].astype(str))
        for receiver_name in conflicting_receiver_names:
            locations = receiver_rows.loc[
                receiver_rows["staname"].astype(str) == receiver_name,
                ["stla", "stlo", "stel"],
            ]
            suffix_index = 0
            for location in locations.itertuples(index=False, name=None):
                while True:
                    suffix = self._receiver_alphabetic_suffix(suffix_index)
                    suffix_index += 1
                    renamed_receiver = f"{receiver_name}_{suffix}"
                    if renamed_receiver not in used_names:
                        break
                used_names.add(renamed_receiver)
                rename_map[(receiver_name, *location)] = renamed_receiver
        return rename_map

    @staticmethod
    def _rename_receiver_column(
        receiver_records,
        name_col,
        latitude_col,
        longitude_col,
        elevation_col,
        rename_map,
    ):
        """Apply a receiver name/location mapping to one record column set."""
        if receiver_records.empty:
            return
        conflicting_names = {key[0] for key in rename_map}
        conflicting_mask = receiver_records[name_col].astype(str).isin(
            conflicting_names
        )
        conflicting_locations = receiver_records.loc[
            conflicting_mask,
            [name_col, latitude_col, longitude_col, elevation_col],
        ]
        receiver_records.loc[conflicting_mask, name_col] = [
            rename_map[(str(name), latitude, longitude, elevation)]
            for name, latitude, longitude, elevation
            in conflicting_locations.itertuples(index=False, name=None)
        ]

    def _rename_receiver_records(self, rename_map):
        """Rename receiver locations consistently in all record types."""
        for receiver_records, field_names in self._iter_receiver_fields():
            self._rename_receiver_column(
                receiver_records,
                *field_names,
                rename_map,
            )

    def remove_duplicate_rec_by_src(self, mode="first"):
        """
        Remove duplicate receivers for the same source.

        :param mode: Either "first" (keep only the first occurrence) or "mean" (average
                     travel time ``tt`` and ``weight`` if present).
        :type mode: str
        :raises ValueError: If an unsupported mode is provided.
        """
        if mode not in ("first", "mean"):
            raise ValueError(f"Invalid mode: {mode!r}. Supported modes are 'first' and 'mean'.")
        # rec_points
        if not self.rec_points.empty:
            before = len(self.rec_points)
            subset = ["src_index", "staname", "phase"]

            if mode == "mean":
                # Exclude subset columns from aggregation dictionary to avoid errors
                agg_cols = [c for c in self.rec_points.columns if c not in subset]
                agg_dict = {col: "first" for col in agg_cols}
                agg_dict["tt"] = "mean"
                if "weight" in self.rec_points.columns:
                    agg_dict["weight"] = "mean"
                
                self.rec_points = self.rec_points.groupby(subset, as_index=False).agg(agg_dict)
            else:
                self.rec_points.drop_duplicates(
                    subset=subset, keep="first", inplace=True, ignore_index=True
                )
            self.rec_points.reset_index(drop=True, inplace=True)
            
            after = len(self.rec_points)
            if before != after:
                self.log.SrcReclog.info(
                    f"Removed {before - after} duplicate receivers in rec_points"
                )

        # rec_points_cs
        if not self.rec_points_cs.empty:
            before = len(self.rec_points_cs)
            # subset includes grouping keys
            subset = ["src_index", "staname1", "staname2", "phase"]

            if mode == "mean":
                agg_cols = [c for c in self.rec_points_cs.columns if c not in subset]
                agg_dict = {col: "first" for col in agg_cols}
                agg_dict["tt"] = "mean"
                if "weight" in self.rec_points_cs.columns:
                    agg_dict["weight"] = "mean"
                
                self.rec_points_cs = self.rec_points_cs.groupby(subset, as_index=False).agg(agg_dict)
            else:
                self.rec_points_cs.drop_duplicates(
                    subset=subset, keep="first", inplace=True, ignore_index=True
                )
            self.rec_points_cs.reset_index(drop=True, inplace=True)

            after = len(self.rec_points_cs)
            if before != after:
                self.log.SrcReclog.info(
                    f"Removed {before - after} duplicate receivers in rec_points_cs"
                )

        # rec_points_cr
        if not self.rec_points_cr.empty:
            before = len(self.rec_points_cr)
            subset = ["staname", "src_index", "src_index2", "phase"]

            if mode == "mean":
                agg_cols = [c for c in self.rec_points_cr.columns if c not in subset]
                agg_dict = {col: "first" for col in agg_cols}
                agg_dict["tt"] = "mean"
                if "weight" in self.rec_points_cr.columns:
                    agg_dict["weight"] = "mean"
                
                self.rec_points_cr = self.rec_points_cr.groupby(subset, as_index=False).agg(agg_dict)
            else:
                self.rec_points_cr.drop_duplicates(
                    subset=subset, keep="first", inplace=True, ignore_index=True
                )
            self.rec_points_cr.reset_index(drop=True, inplace=True)
                
            after = len(self.rec_points_cr)
            if before != after:
                self.log.SrcReclog.info(
                    f"Removed {before - after} duplicate receivers in rec_points_cr"
                )

    def sort(self, by="origin_time"):
        """
        Sort sources by given column

        :param by: Column to sort by, defaults to ``origin_time``
                   available columns are ``origin_time``, ``evla``, ``evlo``, ``evdp``,
                   ``mag``, ``num_rec``, ``event_id``, ``weight``
        :type by: str, optional
        """
        self.src_points.sort_values(by=by, inplace=True)
        self.update()

    def reset_index(self, start=0):
        """
        Reset index of source and receivers.
        """
        # self.src_points.index = np.arange(len(self.src_points))
        # use index in self.sources when self.src_points['event_id'] == self.sources['event_id']
        self.sources.index = np.arange(start, start + len(self.sources))
        new_index = self.src_points["event_id"].map(
            dict(zip(self.sources["event_id"], self.sources.index))
        )

        # reset src_index to be 0, 1, 2, ... for both src_points and rec_points
        self.rec_points["src_index"] = self.rec_points["src_index"].map(
            dict(zip(self.src_points.index, new_index))
        )
        self.rec_points.reset_index(drop=True, inplace=True)

        if not self.rec_points_cs.empty:
            self.rec_points_cs["src_index"] = self.rec_points_cs["src_index"].map(
                dict(zip(self.src_points.index, new_index))
            )
            self.rec_points_cs.reset_index(drop=True, inplace=True)
        
        if not self.rec_points_cr.empty:
            self.rec_points_cr["src_index"] = self.rec_points_cr["src_index"].map(
                dict(zip(self.src_points.index, new_index))
            )
            # update event_id2
            self.rec_points_cr["src_index2"] = self.rec_points_cr["event_id2"].map(
                dict(zip(self.src_points["event_id"], new_index))
            )
            self.rec_points_cr.reset_index(drop=True, inplace=True)

        self.src_points.set_index(new_index, inplace=True)
        self.src_points.index.name = "src_index"

        # reset rec_index to be 0, 1, 2, ... for rec_points
        self.rec_points["rec_index"] = self.rec_points.groupby("src_index").cumcount()
        if not self.rec_points_cs.empty:
            self.rec_points_cs["rec_index1"] = self.rec_points_cs.groupby("src_index").cumcount()
        if not self.rec_points_cr.empty:
            self.rec_points_cr["rec_index"] = self.rec_points_cr.groupby("src_index").cumcount()

    def append(self, sr, **kwargs):
        """
        Append another SrcRec object to the current one
        
        For sources with the same event_id, keep the first one.
        For receivers (rec_points, rec_points_cs, rec_points_cr), merge all data
        under the same event_id and recalculate receiver counts.

        :param sr: Another SrcRec object
        :type sr: SrcRec
        :param kwargs: Additional keyword arguments for updating duplicate receivers
        """
        if not isinstance(sr, SrcRec):
            raise TypeError("Input must be a SrcRec object")

        if self.src_only != sr.src_only:
            raise ValueError("Cannot append src_only and non-src_only SrcRec objects")

        self.reset_index()
        sr.reset_index()
        
        self.log.SrcReclog.info(f"src_points before appending: {self.src_points.shape[0]}")
        self.log.SrcReclog.info(f"rec_points before appending: {self._count_records()}")

        # add column for source file tag if not included
        if "fname" not in self.src_points.columns:
            self.src_points["fname"] = self.fnames[0]
            if not self.src_only:
                self.rec_points["fname"] = self.fnames[0]
                if not self.rec_points_cs.empty:
                    self.rec_points_cs["fname"] = self.fnames[0]
                if not self.rec_points_cr.empty:
                    self.rec_points_cr["fname"] = self.fnames[0]
        if "fname" not in sr.src_points.columns:
            sr.src_points["fname"] = sr.fnames[0]
            if not sr.src_only:
                sr.rec_points["fname"] = sr.fnames[0]
                if not sr.rec_points_cs.empty:
                    sr.rec_points_cs["fname"] = sr.fnames[0]
                if not sr.rec_points_cr.empty:
                    sr.rec_points_cr["fname"] = sr.fnames[0]

        # Create a mapping from sr's event_id to self's src_index
        # For events that exist in both, use self's src_index
        # For new events in sr, they will get new src_index
        event_id_mapping = {}
        
        # Find common event_ids
        common_event_ids = set(self.src_points['event_id']) & set(sr.src_points['event_id'])
        
        if common_event_ids:
            self.log.SrcReclog.info(f"Found {len(common_event_ids)} common event_id(s), keeping the first occurrence")
        
        # Build mapping for existing events in self
        for idx, event_id in zip(self.src_points.index, self.src_points['event_id']):
            event_id_mapping[event_id] = idx
        
        # Separate sr's sources into common and new
        sr_common_mask = sr.src_points['event_id'].isin(common_event_ids)
        sr_new_sources = sr.src_points[~sr_common_mask].copy()
        
        # Append only new sources
        if not sr_new_sources.empty:
            n_src_offset = self.src_points.shape[0]
            self.src_points = pd.concat([self.src_points, sr_new_sources], ignore_index=True)
            self.src_points.index.name = "src_index"
            
            # Add new events to mapping
            for new_idx, event_id in enumerate(sr_new_sources['event_id']):
                event_id_mapping[event_id] = n_src_offset + new_idx
        
        if not self.src_only:
            # Process rec_points
            # Map sr's rec_points to correct src_index based on event_id
            sr_rec_mapped = sr.rec_points.copy()
            sr_rec_mapped['src_index'] = sr_rec_mapped['src_index'].map(
                lambda x: event_id_mapping[sr.src_points.loc[x, 'event_id']]
            )
            self.rec_points = pd.concat(
                [self.rec_points, sr_rec_mapped], ignore_index=True
            )
            
            # Process rec_points_cs
            if not sr.rec_points_cs.empty:
                sr_cs_mapped = sr.rec_points_cs.copy()
                sr_cs_mapped['src_index'] = sr_cs_mapped['src_index'].map(
                    lambda x: event_id_mapping[sr.src_points.loc[x, 'event_id']]
                )
                self.rec_points_cs = pd.concat(
                    [self.rec_points_cs, sr_cs_mapped], ignore_index=True
                )
            
            # Process rec_points_cr
            if not sr.rec_points_cr.empty:
                sr_cr_mapped = sr.rec_points_cr.copy()
                # Map both src_index and src_index2 based on event_id
                sr_cr_mapped['src_index'] = sr_cr_mapped['src_index'].map(
                    lambda x: event_id_mapping[sr.src_points.loc[x, 'event_id']]
                )
                sr_cr_mapped['src_index2'] = sr_cr_mapped['event_id2'].map(
                    lambda eid: event_id_mapping.get(eid, -1)
                )
                # Remove rows where src_index2 is -1 (event_id2 not found)
                sr_cr_mapped = sr_cr_mapped[sr_cr_mapped['src_index2'] != -1]
                
                if not sr_cr_mapped.empty:
                    self.rec_points_cr = pd.concat(
                        [self.rec_points_cr, sr_cr_mapped], ignore_index=True
                    )

        self.update(**kwargs)
        # store fnames
        self.fnames.extend(sr.fnames)
        
        self.log.SrcReclog.info(f"src_points after appending: {self.src_points.shape[0]}")
        self.log.SrcReclog.info(f"rec_points after appending: {self._count_records()}")

    def remove_rec_by_new_src(self,):
        """
        remove ``rec_points`` by new ``src_points``
        """
        self.rec_points = self.rec_points[
            self.rec_points["src_index"].isin(self.src_points.index)
        ]
        if not self.rec_points_cs.empty:
            self.rec_points_cs = self.rec_points_cs[
                self.rec_points_cs["src_index"].isin(self.src_points.index)
            ]
        if not self.rec_points_cr.empty:
            self.rec_points_cr = self.rec_points_cr[
                self.rec_points_cr["src_index"].isin(self.src_points.index)
            ]
            self.rec_points_cr = self.rec_points_cr[
                self.rec_points_cr['event_id2'].isin(self.src_points['event_id'])
            ]
          
    def remove_src_by_new_rec(self):
        """
        remove ``src_points`` by new receivers

        A source is kept if it is referenced by any remaining absolute,
        common-source, or common-receiver record, including the second
        event (``event_id2``) of a common-receiver record.
        """
        keep = self.src_points.index.isin(self.rec_points["src_index"])
        if not self.rec_points_cs.empty:
            keep |= self.src_points.index.isin(self.rec_points_cs["src_index"])
        if not self.rec_points_cr.empty:
            keep |= self.src_points.index.isin(self.rec_points_cr["src_index"])
            keep |= self.src_points["event_id"].isin(
                self.rec_points_cr["event_id2"]
            ).to_numpy()
        self.src_points = self.src_points[keep]

    def update_num_rec(self):
        """
        update num_rec in ``src_points`` by current ``rec_points``
        """
        num_rec = pd.Series(0, index=self.src_points.index, dtype=int)
        for receiver_records in (
            self.rec_points,
            self.rec_points_cr,
            self.rec_points_cs,
        ):
            if receiver_records.empty:
                continue
            counts = receiver_records.groupby("src_index").size()
            matching_indices = counts.index.intersection(num_rec.index)
            num_rec.loc[matching_indices] += counts.loc[matching_indices].astype(int)
        self.src_points["num_rec"] = num_rec

    def update(self, mode="mean"):
        """
        Update ``SrcRec.src_points``, ``SrcRec.rec_points``,
        ``SrcRec.rec_points_cr`` and ``SrcRec.rec_points_cs`` with procedures:

        1. remove receivers by new sources
        2. remove sources by new receivers
        3. update num_rec
        4. reset index
        5. update unique sources and receivers
        6. remove duplicate receivers by source

        :param mode: "first" to keep only the first occurrence of duplicate receivers, "mean" to average travel time, defaults to "mean"
        :type mode: str, optional
        """
        self.update_unique_src_rec()
        self.remove_rec_by_new_src()
        self.remove_src_by_new_rec()
        self.update_num_rec()
        self.reset_index()
        self.remove_duplicate_rec_by_src(mode=mode)
        self.remove_src_by_duplicate_event_id()
        # sort by src_index
        self.src_points.sort_values(by=["src_index"], inplace=True)
        self.rec_points.sort_values(by=["src_index", "rec_index"], inplace=True)
        if not self.rec_points_cr.empty:
            self.rec_points_cr.sort_values(by=["src_index", "rec_index"], inplace=True)
        if not self.rec_points_cs.empty:
            self.rec_points_cs.sort_values(by=["src_index", "rec_index1"], inplace=True)
    
    def remove_src_by_duplicate_event_id(self, keep="first"):
        """
        remove ``src_points`` by duplicated ``event_id``

        :param keep: keep first or last duplicated event_id, defaults to "first"
                     available options are "first" and "last"
        :type keep: str, optional
        """
        self.src_points = self.src_points[
            ~self.src_points["event_id"].duplicated(keep=keep)
        ]
        self.update_num_rec()

    def erase_src_with_no_rec(self):
        """
        erase ``src_points`` with no ``rec_points``
        """
        self.log.SrcReclog.info("src_points before removing: ", self.src_points.shape)
        self.src_points = self.src_points[self.src_points["num_rec"] > 0]
        self.log.SrcReclog.info("src_points after removing: ", self.src_points.shape)

    def erase_duplicate_events(
        self, thre_deg: float, thre_dep: float, thre_time_in_min: float,
        **kwargs
    ):
        """
        check and count how many events are duplicated,
        under given threshold of distance, depth, and time.

        :param thre_deg: threshold of distance in degree
        :type thre_deg: float
        :param thre_dep: threshold of distance in degree
        :type thre_dep: float
        :param thre_time_in_min: hreshold of time in minutes
        :type thre_time_in_min: float
        """

        # sort event data
        self.src_points.sort_values(by=["origin_time", "evlo", "evla"], inplace=True)

        num_duplicated = 99999
        iter_count = 0

        while num_duplicated > 0:
            # difference with row +1
            self.src_points["diff_evlo+1"] = self.src_points["evlo"].diff().abs()
            self.src_points["diff_evla+1"] = self.src_points["evla"].diff().abs()
            self.src_points["diff_evdp+1"] = self.src_points["evdp"].diff().abs()
            self.src_points["diff_time+1"] = self.src_points["origin_time"].diff().abs()
            self.src_points["diff_nrec+1"] = self.src_points["num_rec"].diff()
            # difference with row -1
            self.src_points["diff_evlo-1"] = (
                self.src_points["evlo"].diff(periods=-1).abs()
            )
            self.src_points["diff_evla-1"] = (
                self.src_points["evla"].diff(periods=-1).abs()
            )
            self.src_points["diff_evdp-1"] = (
                self.src_points["evdp"].diff(periods=-1).abs()
            )
            self.src_points["diff_time-1"] = (
                self.src_points["origin_time"].diff(periods=-1).abs()
            )
            self.src_points["diff_nrec-1"] = self.src_points["num_rec"].diff(periods=-1)

            self.src_points["duplicated+1"] = self.src_points.apply(
                lambda x: 1
                if x["diff_evlo+1"] < thre_deg
                and x["diff_evla+1"] < thre_deg
                and x["diff_evdp+1"] < thre_dep
                and x["diff_time+1"] < pd.Timedelta(minutes=thre_time_in_min)
                else 0,
                axis=1,
            )
            self.src_points["duplicated-1"] = self.src_points.apply(
                lambda x: 1
                if x["diff_evlo-1"] < thre_deg
                and x["diff_evla-1"] < thre_deg
                and x["diff_evdp-1"] < thre_dep
                and x["diff_time-1"] < pd.Timedelta(minutes=thre_time_in_min)
                else 0,
                axis=1,
            )

            # drop rows (duplicated == 1 and diff_nrec <= 0)
            self.src_points = self.src_points[
                ~(
                    (self.src_points["duplicated+1"] == 1)
                    & (self.src_points["diff_nrec+1"] < 0)
                )
            ]
            # drow upper row of (duplicated == 1 and diff_nrec > 0)
            self.src_points = self.src_points[
                ~(
                    (self.src_points["duplicated-1"] == 1)
                    & (self.src_points["diff_nrec-1"] <= 0)
                )
            ]

            # print iterate count and number of rows, number of duplicated rows
            num_duplicated = self.src_points[
                (self.src_points["duplicated+1"] == 1)
                | (self.src_points["duplicated-1"] == 1)
            ].shape[0]
            self.log.SrcReclog.info(
                "iteration: {}; num_duplicated: {}".format(iter_count, num_duplicated)
            )

            iter_count += 1

        # erase all columns starting with diff_*
        self.src_points.drop(
            self.src_points.columns[self.src_points.columns.str.startswith("diff_")],
            axis=1,
            inplace=True,
        )
        # erase all clumuns starting with duplicated
        self.src_points.drop(
            self.src_points.columns[
                self.src_points.columns.str.startswith("duplicated")
            ],
            axis=1,
            inplace=True,
        )
        self.update(**kwargs)

    def select_by_phase(self, phase_list, **kwargs):
        """
        select interested phase and remove others

        :param phase_list: List of phases for travel times used for inversion
        :type phase_list: list of str
        """
        if not isinstance(phase_list, (list, tuple, str)):
            raise TypeError("phase_list should be in list or str")
        if isinstance(phase_list, str):
            phase_list = [phase_list]
        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self._count_records())
        )
        self.rec_points = self.rec_points[self.rec_points["phase"].isin(phase_list)]
        self.rec_points_cs = self.rec_points_cs[
            self.rec_points_cs["phase"].isin([f'{ph},cs' for ph in phase_list])
        ]
        self.rec_points_cr = self.rec_points_cr[
            self.rec_points_cr["phase"].isin([f'{ph},cr' for ph in phase_list])
        ]
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self._count_records())
        )

    def select_by_datetime(self, time_range, **kwargs):
        """
        select sources and station in a time range

        :param time_range: Time range defined as [start_time, end_time]
        :type time_range: iterable
        """
        # select source within this time range.
        self.log.SrcReclog.info(
            "src_points before selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self._count_records())
        )
        self.src_points = self.src_points[
            (self.src_points["origin_time"] >= time_range[0])
            & (self.src_points["origin_time"] <= time_range[1])
        ]
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "src_points after selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self._count_records())
        )

    def _remove_receiver_records(self, rec_list):
        """Remove named receivers consistently from all record types."""
        receiver_names = {str(receiver_name) for receiver_name in rec_list}
        for receiver_records, field_names in self._iter_receiver_fields():
            if receiver_records.empty:
                continue
            name_col = field_names[0]
            remove_mask = receiver_records[name_col].astype(str).isin(
                receiver_names
            )
            receiver_records.drop(
                index=receiver_records.index[remove_mask],
                inplace=True,
            )
            receiver_records.reset_index(drop=True, inplace=True)

    def remove_specified_recs(self, rec_list, **kwargs):
        """Remove specified receivers

        Receiver observations are removed from absolute, common-source, and
        common-receiver records.

        :param rec_list: List of receivers to be removed
        :type rec_list: list
        """
        self.log.SrcReclog.info(
            "receiver records before removing: {}".format(self._count_records())
        )
        self._remove_receiver_records(rec_list)
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "receiver records after removing: {}".format(self._count_records())
        )

    def _keep_receiver_records(self, rec_list):
        """Keep only named receivers in all record types."""
        receiver_names = {str(receiver_name) for receiver_name in rec_list}
        for receiver_records, field_names in self._iter_receiver_fields():
            if receiver_records.empty:
                continue
            name_col = field_names[0]
            remove_mask = ~receiver_records[name_col].astype(str).isin(
                receiver_names
            )
            receiver_records.drop(
                index=receiver_records.index[remove_mask],
                inplace=True,
            )
            receiver_records.reset_index(drop=True, inplace=True)

    def select_by_rec_names(self, rec_list, **kwargs):
        """Select receivers by name and remove others

        Only observations of receivers in ``rec_list`` are retained in
        absolute, common-source, and common-receiver records. A
        common-source record is kept only if both of its receivers are
        listed in ``rec_list``.

        :param rec_list: Name(s) of receivers to be retained
        :type rec_list: list or str
        """
        if not isinstance(rec_list, (list, tuple, set, pd.Series, np.ndarray, str)):
            raise TypeError("rec_list should be in list or str")
        if isinstance(rec_list, str):
            rec_list = [rec_list]
        self.log.SrcReclog.info(
            "receiver records before selection: {}".format(self._count_records())
        )
        self._keep_receiver_records(rec_list)
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "receiver records after selection: {}".format(self._count_records())
        )

    def select_by_box_region(self, region, **kwargs):
        """
        Select sources and station in a box region

        :param region: Box region defined as ``[lon1, lon2, lat1, lat2]``
        :type region: iterable
        """
        # select source within this region.
        self.log.SrcReclog.info(
            "src_points before selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self._count_records())
        )
        self.src_points = self.src_points[
            (self.src_points["evlo"] >= region[0])
            & (self.src_points["evlo"] <= region[1])
            & (self.src_points["evla"] >= region[2])
            & (self.src_points["evla"] <= region[3])
        ]

        # Remove receivers whose events have been removed
        self.remove_rec_by_new_src()

        # Remove rest receivers out of region.
        self.rec_points = self.rec_points[
            (self.rec_points["stlo"] >= region[0])
            & (self.rec_points["stlo"] <= region[1])
            & (self.rec_points["stla"] >= region[2])
            & (self.rec_points["stla"] <= region[3])
        ]

        # Remove empty sources
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "src_points after selection: {}".format(self.src_points.shape)
        )
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self.rec_points.shape)
        )

    def select_by_depth(self, dep_min_max, **kwargs):
        """Select sources in a range of depth

        :param dep_min_max: limit of depth, ``[dep_min, dep_max]``
        :type dep_min_max: sequence
        """
        self.log.SrcReclog.info('src_points before selection: {}'.format(self.src_points.shape))
        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self.rec_points.shape)
        )
        self.src_points = self.src_points[
            (self.src_points['evdp'] >= dep_min_max[0]) &
            (self.src_points['evdp'] <= dep_min_max[1])
        ]
        self.update(**kwargs)
        self.log.SrcReclog.info('src_points after selection: {}'.format(self.src_points.shape))
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self.rec_points.shape)
        )

    def calc_distaz(self):
        """Calculate distance and azimuth for each source--receiver pair.

        ``dist_deg`` and ``dist_km`` are the epicentral distance in degrees
        and kilometres, respectively. ``dist_3d_km`` is the three-dimensional
        Euclidean distance calculated from ``dist_km`` and the vertical
        separation. Source depth is in km and receiver elevation is converted
        from m to km.
        """
        output_columns = (
            "dist_deg",
            "dist_km",
            "dist_3d_km",
            "az",
            "baz",
        )
        if self.rec_points.empty:
            for column in output_columns:
                self.rec_points[column] = pd.Series(dtype=float)
            return

        source_indices = self.rec_points["src_index"].to_numpy()
        missing_source_indices = pd.Index(np.unique(source_indices)).difference(
            self.src_points.index
        )
        if not missing_source_indices.empty:
            missing = ", ".join(map(str, missing_source_indices.tolist()))
            raise KeyError(
                f"rec_points references missing src_index values: {missing}"
            )

        source_rows = self.src_points.reindex(source_indices)
        distaz = DistAZ(
            source_rows["evla"].to_numpy(dtype=float),
            source_rows["evlo"].to_numpy(dtype=float),
            self.rec_points["stla"].to_numpy(dtype=float),
            self.rec_points["stlo"].to_numpy(dtype=float),
        )
        epicentral_distance_km = np.asarray(
            distaz.degreesToKilometers(), dtype=float
        )
        vertical_distance_km = (
            source_rows["evdp"].to_numpy(dtype=float)
            + self.rec_points["stel"].to_numpy(dtype=float) / 1000.0
        )

        self.rec_points["dist_deg"] = distaz.delta
        self.rec_points["dist_km"] = epicentral_distance_km
        self.rec_points["dist_3d_km"] = np.hypot(
            epicentral_distance_km, vertical_distance_km
        )
        self.rec_points["az"] = distaz.az
        self.rec_points["baz"] = distaz.baz

    def select_by_distance(
        self,
        dist_min_max,
        recalc_dist=False,
        distance="dist_deg",
        **kwargs,
    ):
        """Select source--receiver pairs in a range of distance.
        
        .. note::
            Absolute arrivals are retained when their epicentral distance is
            in range. Common-source and common-receiver records are retained
            only when both of their source--receiver distances are in range.

        :param dist_min_max: Distance limits, ``[dist_min, dist_max]``. Their
                             unit follows ``distance``.
        :type dist_min_max: list or tuple
        :param recalc_dist: Recalculate distance fields even when the selected
                           field exists, defaults to ``False``.
        :type recalc_dist: bool
        :param distance: Distance field used for selection. Choose
                         ``"dist_deg"`` for degrees or ``"dist_km"`` for km,
                         defaults to ``"dist_deg"``.
        :type distance: str
        """
        if distance not in {"dist_deg", "dist_km"}:
            raise ValueError(
                "distance must be either 'dist_deg' or 'dist_km'"
            )

        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self._count_records())
        )
        if (distance not in self.rec_points) or recalc_dist:
            self.log.SrcReclog.info("Calculating epicentral distance...")
            self.calc_distaz()

        selected_distance = self.rec_points[distance]
        mask = (selected_distance < dist_min_max[0]) | (
            selected_distance > dist_min_max[1]
        )
        drop_idx = self.rec_points[mask].index
        self.rec_points = self.rec_points.drop(index=drop_idx)
        self._filter_double_difference_by_distance(
            dist_min_max, distance=distance
        )
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self._count_records())
        )

    @staticmethod
    def _regression_keep_mask(records, std_multiplier, distance="dist_deg"):
        """Return a mask for finite records within the residual limit."""
        finite = np.isfinite(records[distance].to_numpy(dtype=float)) & \
                 np.isfinite(records["tt"].to_numpy(dtype=float))
        valid = records.loc[finite]
        keep = pd.Series(False, index=records.index, dtype=bool)

        if len(valid) < 2 or valid[distance].nunique() < 2:
            keep.loc[valid.index] = True
            return keep, None

        slope, intercept, residual_std = fit_linear_regression(
            valid[distance], valid["tt"]
        )
        residual = valid["tt"] - (slope * valid[distance] + intercept)
        keep.loc[valid.index] = (
            np.isclose(residual, 0.0) if residual_std == 0
            else np.abs(residual) <= std_multiplier * residual_std
        )
        return keep, (slope, intercept, residual_std)

    def linear_regression(
        self,
        phase=None,
        recalc_dist=False,
        distance="dist_3d_km",
    ):
        """Fit travel time as a linear function of distance.

        This method only computes regression parameters; it does not filter
        travel-time records. Non-finite distance/travel-time pairs are ignored
        by the fit.

        :param phase: Fit only this phase. When ``None``, all phases are used,
                      defaults to ``None``.
        :type phase: str or None
        :param recalc_dist: Recalculate distance fields even when the selected
                           field exists, defaults to ``False``.
        :type recalc_dist: bool
        :param distance: Independent variable used by the fit. Choose
                         ``"dist_deg"`` for epicentral distance in degrees or
                         ``"dist_km"`` for epicentral distance in km, or
                         ``"dist_3d_km"`` for three-dimensional
                         source--receiver distance in km, defaults to
                         ``"dist_3d_km"``.
        :type distance: str
        :return: ``(slope, intercept, residual_std)``. Slope is in s/degree
                 for ``dist_deg`` or s/km for the kilometre fields; the other
                 values are in s.
        :rtype: tuple of float
        """
        if phase is not None and not isinstance(phase, str):
            raise TypeError("phase must be a string or None")
        if distance not in {"dist_deg", "dist_km", "dist_3d_km"}:
            raise ValueError(
                "distance must be 'dist_deg', 'dist_km', or 'dist_3d_km'"
            )

        if (distance not in self.rec_points) or recalc_dist:
            self.log.SrcReclog.info("Calculating source--receiver distance...")
            self.calc_distaz()

        records = self.rec_points
        if phase is not None:
            records = records.loc[records["phase"] == phase]
            if records.empty:
                raise ValueError(
                    "No absolute travel-time records found for phase "
                    f"{phase!r}"
                )

        return fit_linear_regression(records[distance], records["tt"])

    def _filter_double_difference_by_arrivals(self):
        """Remove double differences whose absolute arrivals were rejected."""
        arrivals = set(
            self.rec_points[["src_index", "staname", "phase"]]
            .itertuples(index=False, name=None)
        )
        specs = (
            ("rec_points_cs", ",cs",
             (("src_index", "staname1"), ("src_index", "staname2")),
             "common-source"),
            ("rec_points_cr", ",cr",
             (("src_index", "staname"), ("src_index2", "staname")),
             "common-receiver"),
        )

        for attr, suffix, endpoints, label in specs:
            records = getattr(self, attr)
            if records.empty:
                continue

            phases = records["phase"].map(
                lambda phase: phase[:-len(suffix)]
                if isinstance(phase, str) and phase.endswith(suffix)
                else phase
            )
            keep = np.ones(len(records), dtype=bool)
            for src_col, sta_col in endpoints:
                keys = zip(records[src_col], records[sta_col], phases)
                keep &= np.fromiter(
                    (key in arrivals for key in keys), bool, len(records)
                )

            setattr(self, attr, records.loc[keep])
            self.log.SrcReclog.info(
                "Removed {} corresponding {} records".format(
                    len(records) - np.count_nonzero(keep), label
                )
            )

    def _filter_double_difference_by_distance(
        self,
        dist_min_max,
        distance="dist_deg",
    ):
        """Keep double differences whose two endpoint distances are in range."""
        min_distance, max_distance = dist_min_max

        def calculate_distance(lat1, lon1, lat2, lon2):
            distaz = DistAZ(lat1, lon1, lat2, lon2)
            if distance == "dist_km":
                return distaz.degreesToKilometers()
            return distaz.delta

        def in_range(values):
            values = np.asarray(values, dtype=float)
            return (
                np.isfinite(values)
                & (values >= min_distance)
                & (values <= max_distance)
            )

        if not self.rec_points_cs.empty:
            records = self.rec_points_cs
            source_latitudes = self.src_points["evla"].reindex(
                records["src_index"]
            ).to_numpy()
            source_longitudes = self.src_points["evlo"].reindex(
                records["src_index"]
            ).to_numpy()
            distance1 = calculate_distance(
                source_latitudes,
                source_longitudes,
                records["stla1"].to_numpy(),
                records["stlo1"].to_numpy(),
            )
            distance2 = calculate_distance(
                source_latitudes,
                source_longitudes,
                records["stla2"].to_numpy(),
                records["stlo2"].to_numpy(),
            )
            keep = in_range(distance1) & in_range(distance2)
            self.rec_points_cs = records.loc[keep]
            self.log.SrcReclog.info(
                "Removed {} common-source records outside the distance "
                "range".format(len(records) - np.count_nonzero(keep))
            )

        if not self.rec_points_cr.empty:
            records = self.rec_points_cr
            source_latitudes = self.src_points["evla"].reindex(
                records["src_index"]
            ).to_numpy()
            source_longitudes = self.src_points["evlo"].reindex(
                records["src_index"]
            ).to_numpy()
            station_latitudes = records["stla"].to_numpy()
            station_longitudes = records["stlo"].to_numpy()
            distance1 = calculate_distance(
                source_latitudes,
                source_longitudes,
                station_latitudes,
                station_longitudes,
            )
            distance2 = calculate_distance(
                records["evla2"].to_numpy(),
                records["evlo2"].to_numpy(),
                station_latitudes,
                station_longitudes,
            )
            keep = in_range(distance1) & in_range(distance2)
            self.rec_points_cr = records.loc[keep]
            self.log.SrcReclog.info(
                "Removed {} common-receiver records outside the distance "
                "range".format(len(records) - np.count_nonzero(keep))
            )

    def select_by_linear_regression(self, std_multiplier=3.0,
                                    recalc_dist=False, separate_phase=True,
                                    distance="dist_3d_km",
                                    **kwargs):
        """Select absolute travel times by linear-regression residual.

        A straight line is fitted between the selected distance and travel
        time. Records whose absolute residual is greater than ``std_multiplier``
        times the residual standard deviation are removed. By default each
        phase is fitted separately so that phases with different apparent
        velocities are not mixed.

        .. note::
            This criterion only applies to absolute travel-time data in
            :attr:`rec_points`. A double-difference record is removed when
            either of its corresponding absolute travel times is rejected.

        :param std_multiplier: Multiplier applied to the residual standard
                               deviation, defaults to 3.
        :type std_multiplier: float
        :param recalc_dist: Recalculate distance fields even when the selected
                           field exists, defaults to False.
        :type recalc_dist: bool
        :param separate_phase: Fit each phase separately, defaults to True.
        :type separate_phase: bool
        :param distance: Independent variable used by the fit. Choose
                         ``"dist_deg"`` for epicentral distance in degrees or
                         ``"dist_km"`` for epicentral distance in km, or
                         ``"dist_3d_km"`` for three-dimensional
                         source--receiver distance in km, defaults to
                         ``"dist_3d_km"``.
        :type distance: str
        :return: Mapping from phase name to
                 ``(slope, intercept, residual_std)``. When
                 ``separate_phase=False``, the key is ``"all"``.
        :rtype: dict
        """
        if (not np.isscalar(std_multiplier)
                or not np.isfinite(std_multiplier)
                or std_multiplier <= 0):
            raise ValueError("std_multiplier must be a positive finite number")
        if distance not in {"dist_deg", "dist_km", "dist_3d_km"}:
            raise ValueError(
                "distance must be 'dist_deg', 'dist_km', or 'dist_3d_km'"
            )

        self.log.SrcReclog.info(
            "rec_points before travel-time selection: {}".format(
                self.rec_points.shape[0]
            )
        )
        if (distance not in self.rec_points) or recalc_dist:
            self.log.SrcReclog.info("Calculating source--receiver distance...")
            self.calc_distaz()

        keep = pd.Series(False, index=self.rec_points.index, dtype=bool)
        groups = (self.rec_points.groupby("phase", dropna=False)
                  if separate_phase else [("all", self.rec_points)])
        regression_params = {}

        for phase, records in groups:
            group_keep, params = self._regression_keep_mask(
                records, std_multiplier, distance=distance
            )
            keep.loc[records.index] = group_keep
            if params is not None:
                regression_params[phase] = params

        self.rec_points = self.rec_points.loc[keep]
        self._filter_double_difference_by_arrivals()
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "rec_points after travel-time selection: {}".format(
                self.rec_points.shape[0]
            )
        )
        return regression_params

    def select_by_constant_velocity(
        self,
        velocity,
        tt_res_range,
        distance="dist_km",
        recalc_dist=False,
        **kwargs,
    ):
        """Select arrivals around a constant-velocity travel-time curve.

        An arrival is retained when its travel-time residual satisfies

        ``tt_res_range[0] < tt - distance / velocity < tt_res_range[1]``.

        ``distance`` may be ``"dist_km"`` for epicentral distance or
        ``"dist_3d_km"`` for three-dimensional distance. Both are measured in
        kilometres. The residual bounds may be asymmetric. Non-finite
        distances or travel times are removed.

        .. note::
            This criterion only applies to absolute travel-time data in
            :attr:`rec_points`. A double-difference record is removed when
            either corresponding absolute arrival is rejected.

        :param velocity: Constant reference velocity in kilometres per second.
        :type velocity: float
        :param tt_res_range: Exclusive travel-time residual range in seconds,
                             ``(min_residual, max_residual)``.
        :type tt_res_range: list or tuple
        :param distance: Distance used to calculate the reference travel time;
                         either ``"dist_km"`` for epicentral distance or
                         ``"dist_3d_km"`` for three-dimensional distance,
                         defaults to ``"dist_km"``.
        :type distance: str, optional
        :param recalc_dist: Recalculate distance even when the selected
                           distance column exists, defaults to False.
        :type recalc_dist: bool
        """
        if (
            not isinstance(distance, str)
            or distance not in {"dist_km", "dist_3d_km"}
        ):
            raise ValueError(
                "distance must be either 'dist_km' or 'dist_3d_km'"
            )

        if (
            not isinstance(velocity, Real)
            or isinstance(velocity, (bool, np.bool_))
            or not np.isfinite(velocity)
            or velocity <= 0
        ):
            raise ValueError("velocity must be a positive finite number")

        try:
            min_residual, max_residual = tt_res_range
        except (TypeError, ValueError):
            raise ValueError(
                "tt_res_range must contain exactly two finite numbers"
            ) from None
        if not all(
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value)
            for value in (min_residual, max_residual)
        ):
            raise ValueError(
                "tt_res_range must contain exactly two finite numbers"
            )
        if min_residual > max_residual:
            raise ValueError(
                "tt_res_range minimum must not exceed its maximum"
            )

        self.log.SrcReclog.info(
            "src_points before constant-velocity selection: {}".format(
                self.src_points.shape[0]
            )
        )
        self.log.SrcReclog.info(
            "rec_points before constant-velocity selection: {}".format(
                self.rec_points.shape[0]
            )
        )
        if (distance not in self.rec_points) or recalc_dist:
            self.log.SrcReclog.info("Calculating epicentral distance...")
            self.calc_distaz()

        distances_km = self.rec_points[distance].to_numpy(dtype=float)
        travel_times = self.rec_points["tt"].to_numpy(dtype=float)
        residuals = travel_times - distances_km / velocity
        keep = (
            np.isfinite(distances_km)
            & np.isfinite(travel_times)
            & (residuals > min_residual)
            & (residuals < max_residual)
        )

        self.rec_points = self.rec_points.loc[keep]
        self._filter_double_difference_by_arrivals()
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "src_points after constant-velocity selection: {}".format(
                self.src_points.shape[0]
            )
        )
        self.log.SrcReclog.info(
            "rec_points after constant-velocity selection: {}".format(
                self.rec_points.shape[0]
            )
        )

    def select_by_azi_gap(self, max_azi_gap: float, **kwargs):
        """Select sources with azimuthal gap greater and equal than a number
    
        :param azi_gap: threshold of minimum azimuthal gap
        :type azi_gap: float
        """
        self.log.SrcReclog.info(
            "src_points before selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self._count_records())
        )
        if ("az" not in self.rec_points):
            self.log.SrcReclog.info("Calculating azimuth...")
            self.calc_distaz()
        # calculate maximum azimuthal gap for each source
        def calc_azi_gap(az):
            sorted_az = np.sort(az)
            az_diffs = np.diff(np.concatenate((sorted_az, [sorted_az[0] + 360])))
            return np.max(az_diffs)
        max_gap = self.rec_points.groupby('src_index')['az'].apply(lambda x: calc_azi_gap(x.values))
        self.src_points = self.src_points[(max_gap < max_azi_gap)]     
        
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "src_points after selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self._count_records())
        )

    def select_by_num_rec(self, num_rec: int, **kwargs):
        """select sources with recievers greater and equal than a number

        :param num_rec: threshold of minimum receiver number
        :type num_rec: int
        """
        self.update_num_rec()
        self.log.SrcReclog.info(
            "src_points before selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points before selection: {}".format(self._count_records())
        )
        self.src_points = self.src_points[(self.src_points["num_rec"] >= num_rec)]
        # self.remove_rec_by_new_src()
        self.update(**kwargs)
        self.log.SrcReclog.info(
            "src_points after selection: {}".format(self.src_points.shape[0])
        )
        self.log.SrcReclog.info(
            "rec_points after selection: {}".format(self._count_records())
        )

    def _evt_group(self, d_deg: float, d_km: float):
        """group events by grid size

        :param d_deg: grid size along lat and lon in degree
        :type d_deg: float
        :param d_km: grid size along depth axis in km
        :type d_km: float
        """
        # add 'lat_group' and 'lon_group' to src_points by module d_deg
        self.src_points["lat_group"] = self.src_points["evla"].apply(
            lambda x: int(x / d_deg)
        )
        self.src_points["lon_group"] = self.src_points["evlo"].apply(
            lambda x: int(x / d_deg)
        )
        self.src_points["dep_group"] = self.src_points["evdp"].apply(
            lambda x: int(x / d_km)
        )
        # sort src_points by 'lat_group' and 'lon_group' and 'dep_group'
        self.src_points = self.src_points.sort_values(
            by=["lat_group", "lon_group", "dep_group"]
        )

    def select_one_event_in_each_subgrid(self, d_deg: float, d_km: float, **kwargs):
        """select one event in each subgrid

        :param d_deg: grid size along lat and lon in degree
        :type d_deg: float
        :param d_km: grid size along depth axis in km
        :type d_km: float
        """

        self.log.SrcReclog.info(
            "src_points before selection: {}".format(self.src_points.shape[0])
        )
        # self.log.SrcReclog.info("processing... (this may take a few minutes)")

        # store index of src_points as 'src_index'
        # self.src_points["src_index"] = self.src_points.index
        
        # group events by grid size
        self._evt_group(d_deg, d_km)

        # find all events in the same lat_group and lon_group and dep_group
        # and keep only on with largest nrec
        self.src_points = self.src_points.groupby(
            ["lat_group", "lon_group", "dep_group"]
        ).apply(lambda x: x.sort_values(by="num_rec", ascending=False).iloc[0])

        # drop 'lat_group' and 'lon_group' and 'dep_group'
        self.src_points = self.src_points.drop(
            columns=["lat_group", "lon_group", "dep_group"]
        )

        # restore index from 'src_index'
        self.src_points = self.src_points.set_index("src_index")

        # sort src_points by index
        self.src_points = self.src_points.sort_index()

        self.log.SrcReclog.info(
            "src_points after selection: {}".format(self.src_points.shape[0])
        )

        # remove rec_points by new src_points
        # self.remove_rec_by_new_src()
        self.update(**kwargs)

    def box_weighting(
        self,
        d_deg: float,
        d_km: float | None = None,
        obj="both",
        dd_weight="average",
    ):
        """Weighting sources and receivers by number in each subgrid

        :param d_deg: grid size along lat and lon in degree
        :type d_deg: float
        :param d_km: Grid size along the depth axis in km. Required only when
                     ``obj="src"`` or ``obj="both"``, defaults to ``None``.
        :type d_km: float, optional
        :param obj: Object to be weighted, options: ``src``, ``rec`` or ``both``, defaults to ``both``
        :type obj: str, optional
        :param dd_weight: Weighting method for double difference, options: ``average``, `multiply`, defaults to ``average``
        """
        if obj in {"src", "both"} and d_km is None:
            raise ValueError(
                "d_km is required when obj is 'src' or 'both'"
            )

        if obj == "src":
            self._box_weighting_ev(d_deg, d_km)
        elif obj == "rec":
            self._box_weighting_st(d_deg, dd_weight)
        elif obj == "both":
            self._box_weighting_ev(d_deg, d_km)
            self._box_weighting_st(d_deg, dd_weight)
        else:
            self.log.SrcReclog.error(
                "Only 'src', 'rec' or 'both' are supported for obj"
            )

    def _box_weighting_ev(self, d_deg: float, d_km: float):
        """Weighting sources by number of sources in each subgrid

        :param d_deg: grid size along lat and lon in degree
        :type d_deg: float
        :param d_km: grid size along depth axis in km
        :type d_km: float
        """
        self.log.SrcReclog.info(
            "Box weighting for sources: d_deg={}, d_km={}".format(d_deg, d_km)
        )

        # group events by grid size
        self._evt_group(d_deg, d_km)

        # count num of sources in the same lat_group and lon_group and dep_group
        self.src_points["num_sources"] = self.src_points.groupby(
            ["lat_group", "lon_group", "dep_group"]
        )["lat_group"].transform("count")

        # calculate weight for each event
        self.src_points["weight"] = 1 / np.sqrt(self.src_points["num_sources"])

        # assign weight to sources
        self.sources["weight"] = self.sources.apply(
            lambda x: self.src_points[
                (self.src_points["event_id"] == x["event_id"])
            ]["weight"].values[0],
            axis=1,
        )

        # drop 'lat_group' and 'lon_group' and 'dep_group'
        self.src_points = self.src_points.drop(
            columns=["lat_group", "lon_group", "dep_group", "num_sources"]
        )

    def _box_weighting_st(self, d_deg: float, dd_weight='average'):
        """Weight receivers by density in two-dimensional horizontal cells.

        Receiver elevation is intentionally ignored. Stations are grouped
        only by latitude and longitude.

        :param d_deg: grid size along lat and lon in degree
        :type d_deg: float
        """
        if not isinstance(d_deg, Real) or not np.isfinite(d_deg) or d_deg <= 0:
            raise ValueError("d_deg must be a positive finite number")

        self.log.SrcReclog.info(
            "Box weighting for receivers: d_deg={}".format(d_deg)
        )

        duplicate_receiver_count = self.receivers.duplicated(
            subset="staname"
        ).sum()
        if duplicate_receiver_count:
            self.log.SrcReclog.warning(
                "Found %d duplicate receiver rows by staname; keeping the "
                "first occurrence for box_weighting",
                duplicate_receiver_count,
            )
            self.receivers = self.receivers.drop_duplicates(
                subset="staname", keep="first", ignore_index=True
            )

        horizontal_coordinates = self.receivers[["stla", "stlo"]].to_numpy(
            dtype=float
        )
        if not np.isfinite(horizontal_coordinates).all():
            raise ValueError("receiver latitude and longitude must be finite")
        horizontal_groups = np.trunc(
            horizontal_coordinates / d_deg
        ).astype(np.int64)
        self.receivers[["lat_group", "lon_group"]] = horizontal_groups

        self.receivers["num_receivers"] = self.receivers.groupby(
            ["lat_group", "lon_group"]
        )["lat_group"].transform("count")
        self.receivers["weight"] = np.reciprocal(
            np.sqrt(self.receivers["num_receivers"].to_numpy(dtype=float))
        )

        receiver_weights = dict(zip(
            self.receivers["staname"],
            self.receivers["weight"],
        ))
        self.rec_points["weight"] = self.rec_points["staname"].map(
            receiver_weights
        )

        if not self.rec_points_cs.empty:
            weight1 = self.rec_points_cs["staname1"].map(receiver_weights)
            weight2 = self.rec_points_cs["staname2"].map(receiver_weights)
            self.rec_points_cs["weight"] = self._cal_dd_weight(
                weight1, weight2, dd_weight
            )

        if not self.rec_points_cr.empty:
            source_weights = dict(zip(
                self.src_points["event_id"],
                self.src_points["weight"],
            ))
            receiver_weight = self.rec_points_cr["staname"].map(
                receiver_weights
            )
            source_weight = self.rec_points_cr["event_id2"].map(
                source_weights
            )
            self.rec_points_cr["weight"] = self._cal_dd_weight(
                receiver_weight, source_weight, dd_weight
            )

        self.receivers = self.receivers.drop(
            columns=["lat_group", "lon_group", "num_receivers"]
        )

    def count_events_per_station(self):
        """
        count events per station
        """
        # count the number of staname
        self.rec_points["num_events"] = (
            self.rec_points.groupby("staname").cumcount() + 1
        )
        # reflect the total number of events for each station
        self.rec_points["num_events"] = self.rec_points.groupby("staname")[
            "num_events"
        ].transform("max")

    def generate_double_difference(self, type='cs', max_azi_gap=15, max_dist_gap=2.5,
                                    dd_weight='average', recalc_baz=False,
                                    same_phase=True, dis_type='dis_dif', **kwargs):
        """
        Generate double difference data

        :param type: Type of double difference, options: ``cr``, ``cs`` or ``both``, defaults to ``cs``
        :type type: str, optional
        :param max_azi_gap: Maximum azimuthal gap for selecting events, defaults to 15
        :type max_azi_gap: float, optional
        :param max_dist_gap: Maximum distance gap in degrees for selecting
                             pairs, defaults to 2.5
        :type max_dist_gap: float, optional
        :param dd_weight: Weighting method for double difference, options: ``average``, ``multiply``, defaults to ``average``
        :param recalc_baz: Recalculate azimuth and back azimuth, defaults to ``False``
        :type recalc_baz: bool, optional
        :param same_phase: Only pair records with the same phase, defaults to ``True``
        :type same_phase: bool, optional
        :param dis_type: Distance constraint type. ``"dis_dif"`` compares the
                         difference between the two source--receiver
                         epicentral distances. ``"dis_pair"`` compares the
                         station--station separation for common-source pairs
                         and event--event separation for common-receiver
                         pairs, defaults to ``"dis_dif"``.
        :type dis_type: str, optional

        ``self.rec_points_cr`` or ``self.rec_points_cs`` are generated
        """

        if dis_type not in {"dis_dif", "dis_pair"}:
            raise ValueError("dis_type must be either 'dis_dif' or 'dis_pair'")

        if ("dist_deg" not in self.rec_points or "baz" not in self.rec_points) or recalc_baz:
            self.calc_distaz()

        if type == 'cs':
            self._generate_cs(max_azi_gap, max_dist_gap, dd_weight, same_phase, dis_type)
        elif type == 'cr':
            self._generate_cr(max_azi_gap, max_dist_gap, dd_weight, same_phase, dis_type)
        elif type == 'both':
            self._generate_cs(max_azi_gap, max_dist_gap, dd_weight, same_phase, dis_type)
            self._generate_cr(max_azi_gap, max_dist_gap, dd_weight, same_phase, dis_type)
        else:
            self.log.SrcReclog.error(
                "Only 'cs', 'cr' or 'both' are supported for type of double difference"
            )

        self.update(**kwargs)

    def _generate_cs(self, max_azi_gap, max_dist_gap, dd_weight='average',
                     same_phase=True, dis_type='dis_dif'):
        names, _ = setup_rec_points_dd('cs')
        self.rec_points_cs = pd.DataFrame(columns=names)
        src = self.rec_points.groupby("src_index")
        dd_data = []
        for idx, rec_data in tqdm.tqdm(
                src, total=len(src),
                desc="Generating cs",
            ):
            if rec_data.shape[0] < 2:
                continue
            baz_values = rec_data['baz'].values
            dist_deg_values = rec_data['dist_deg'].values
            rec_indices = rec_data['rec_index'].values
            stanames = rec_data['staname'].values
            stlas = rec_data['stla'].values
            stlos = rec_data['stlo'].values
            stels = rec_data['stel'].values
            tts = rec_data['tt'].values
            phases = rec_data['phase'].values
            weights = rec_data['weight'].values
            for i in range(rec_data.shape[0]):
                for j in range(i + 1, rec_data.shape[0]):
                    baz_gap = abs(
                        (baz_values[i] - baz_values[j] + 180) % 360 - 180
                    )
                    if dis_type == "dis_pair":
                        dist_gap = DistAZ(
                            stlas[i], stlos[i], stlas[j], stlos[j]
                        ).delta
                    else:
                        dist_gap = abs(dist_deg_values[i] - dist_deg_values[j])
                    if (
                        baz_gap < max_azi_gap
                        and dist_gap < max_dist_gap
                        and (not same_phase or phases[i] == phases[j])
                    ):
                        data_row = {
                            "src_index": idx,
                            "rec_index1": rec_indices[i],
                            "staname1": stanames[i],
                            "stla1": stlas[i],
                            "stlo1": stlos[i],
                            "stel1": stels[i],
                            "rec_index2": rec_indices[j],
                            "staname2": stanames[j],
                            "stla2": stlas[j],
                            "stlo2": stlos[j],
                            "stel2": stels[j],
                            "phase": f"{phases[i]},cs",
                            "tt": tts[i] - tts[j],
                            "weight": self._cal_dd_weight(weights[i], weights[j], dd_weight),
                        }
                        # set src_index to index
                        dd_data.append(data_row)
        if dd_data:
            self.rec_points_cs = pd.DataFrame(dd_data)
        self.log.SrcReclog.info(
            "rec_points_cs after generation: {}".format(self.rec_points_cs.shape)
        )

    def _generate_cr(self, max_azi_gap, max_dist_gap, dd_weight='average',
                     same_phase=True, dis_type='dis_dif'):
        names, _ = setup_rec_points_dd('cr')
        self.rec_points_cr = pd.DataFrame(columns=names)
        src_id = self.src_points["event_id"].values
        src_la = self.src_points["evla"].values
        src_lo = self.src_points["evlo"].values
        src_dp = self.src_points["evdp"].values
        src_weights = self.src_points["weight"].values
        results = []
        for rec in tqdm.tqdm(
                self.receivers.itertuples(index=False),
                total=len(self.receivers),
                desc="Generating cr"
            ):
            rec_data = self.rec_points[self.rec_points["staname"] == rec.staname]
            if rec_data.shape[0] < 2:
                continue
            baz_values = rec_data['baz'].values
            dist_deg_values = rec_data['dist_deg'].values
            rec_indices = rec_data['rec_index'].values
            src_indices = rec_data['src_index'].values
            rec_weights = rec_data['weight'].values
            rec_phases = rec_data['phase'].values
            tts = rec_data['tt'].values
            for i in range(rec_data.shape[0]):
                for j in range(i + 1, rec_data.shape[0]):
                    src_index = src_indices[j]
                    baz_gap = abs(
                        (baz_values[i] - baz_values[j] + 180) % 360 - 180
                    )
                    if dis_type == "dis_pair":
                        dist_gap = DistAZ(
                            src_la[src_indices[i]], src_lo[src_indices[i]],
                            src_la[src_index], src_lo[src_index],
                        ).delta
                    else:
                        dist_gap = abs(dist_deg_values[i] - dist_deg_values[j])
                    if (
                        baz_gap < max_azi_gap
                        and dist_gap < max_dist_gap
                        and (not same_phase or rec_phases[i] == rec_phases[j])
                    ):
                        data_row = {
                            "src_index": src_indices[i],
                            "rec_index": rec_indices[i],
                            "staname": rec.staname,
                            "stla": rec.stla,
                            "stlo": rec.stlo,
                            "stel": rec.stel,
                            "src_index2": src_index,
                            "event_id2": src_id[src_index],
                            "evla2": src_la[src_index],
                            "evlo2": src_lo[src_index],
                            "evdp2": src_dp[src_index],
                            "phase": f"{rec_phases[i]},cr",
                            "tt": tts[i] - tts[j],
                            "weight": self._cal_dd_weight(src_weights[src_index], rec_weights[i], dd_weight),
                        }
                        results.append(data_row)

        if results:
            self.rec_points_cr = pd.DataFrame(results)
        self.log.SrcReclog.info(
            "rec_points_cr after generation: {}".format(self.rec_points_cr.shape)
        )

    def _count_records(self):
        count = 0
        count += self.rec_points.shape[0]
        count += self.rec_points_cs.shape[0]
        count += self.rec_points_cr.shape[0]
        return count

    def _calc_weights(self, lat, lon, scale):
        """Calculate inverse-density weights normalized to a maximum of one."""
        if not isinstance(scale, Real) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be a positive finite number")

        points_rad = np.column_stack((
            np.asarray(lat, dtype=float),
            np.asarray(lon, dtype=float),
        ))
        if len(points_rad) == 0:
            return np.empty(0, dtype=float)
        if not np.isfinite(points_rad).all():
            raise ValueError("latitude and longitude must be finite")

        np.deg2rad(points_rad, out=points_rad)
        distances = haversine_distances(points_rad)
        mean_distance = distances.mean()
        if np.isclose(mean_distance, 0.0):
            return np.ones(len(points_rad), dtype=float)

        distances /= scale * mean_distance
        np.square(distances, out=distances)
        distances *= -1.0
        np.exp(distances, out=distances)
        weights = np.reciprocal(distances.sum(axis=0))
        return weights / weights.max()
    
    def _cal_dd_weight(self, w1, w2, dd_weight='average'):
        if dd_weight == "average":
            return (w1 + w2) / 2
        elif dd_weight == "multiply":
            return w1 * w2
        else:
            raise ValueError("Only 'average' or 'multiply' are supported for dd_weight")

    def geo_weighting(self, scale=0.5, obj="both", dd_weight="average"):
        """Calculate and assign normalized geographical weights.

        Source and receiver weights are normalized so that the maximum of
        each calculated population is one before weights are propagated to
        absolute and double-difference records. Consequently, all generated
        weights are no greater than one.

        :param scale: Scale of reference distance parameter. 
                      See equation 22 in Ruan et al., (2019). The reference distance is given by ``scale* dis_average``, defaults to 0.5
        :type scale: float, optional
        :param obj: Object to be weighted, options: ``src``, ``rec`` or ``both``, defaults to ``both``
        :type obj: str, optional
        :param dd_weight: Weighting method for double difference data, options: ``average`` or ``multiply``, defaults to ``average``
        """

        if obj not in {"src", "rec", "both"}:
            raise ValueError("obj must be 'src', 'rec', or 'both'")
        if dd_weight not in {"average", "multiply"}:
            raise ValueError(
                "Only 'average' or 'multiply' are supported for dd_weight"
            )

        if obj in {"src", "both"}:
            self.src_points["weight"] = self._calc_weights(
                self.src_points["evla"], self.src_points["evlo"], scale
            )
            source_weights = dict(zip(
                self.src_points["event_id"],
                self.src_points["weight"],
            ))
            self.sources["weight"] = self.sources["event_id"].map(
                source_weights
            )

        if obj in {"rec", "both"}:
            duplicate_receiver_count = self.receivers.duplicated(
                subset="staname"
            ).sum()
            if duplicate_receiver_count:
                self.log.SrcReclog.warning(
                    "Found %d duplicate receiver rows by staname; keeping "
                    "the first occurrence for geo_weighting",
                    duplicate_receiver_count,
                )
                self.receivers = self.receivers.drop_duplicates(
                    subset="staname", keep="first", ignore_index=True
                )

            weights = self._calc_weights(
                self.receivers['stla'],
                self.receivers['stlo'],
                scale
            )
            self.receivers['weight'] = weights
            receiver_weights = dict(zip(
                self.receivers["staname"],
                self.receivers["weight"],
            ))
            self.rec_points["weight"] = self.rec_points["staname"].map(
                receiver_weights
            )

            if not self.rec_points_cs.empty:
                weight1 = self.rec_points_cs["staname1"].map(
                    receiver_weights
                )
                weight2 = self.rec_points_cs["staname2"].map(
                    receiver_weights
                )
                self.rec_points_cs["weight"] = self._cal_dd_weight(
                    weight1, weight2, dd_weight
                )

            if not self.rec_points_cr.empty:
                source_weights = dict(zip(
                    self.src_points["event_id"],
                    self.src_points["weight"],
                ))
                receiver_weight = self.rec_points_cr["staname"].map(
                    receiver_weights
                )
                source_weight = self.rec_points_cr["event_id2"].map(
                    source_weights
                )
                self.rec_points_cr["weight"] = self._cal_dd_weight(
                    receiver_weight, source_weight, dd_weight
                )

    def add_noise(self, range_in_sec=0.1, mean_in_sec=0.0, shape="gaussian"):
        """Add random noise on travel time

        :param mean_in_sec: Mean of the noise in sec, defaults to 0.0
        :type mean_in_sec: float, optional
        :param range_in_sec: Maximun noise in sec, defaults to 0.1
        :type range_in_sec: float, optional
        :param shape: shape of the noise distribution probability
        :type shape: str. options: gaussian or uniform
        """
        self.log.SrcReclog.info(f"Adding {shape} noise to travel time data...")
        for rec_type in [self.rec_points, self.rec_points_cs, self.rec_points_cr]:
            if rec_type.empty:
                continue
            if rec_type.equals(self.rec_points_cs) or rec_type.equals(self.rec_points_cr):
                range_in_sec = range_in_sec * np.sqrt(2)
            if shape == "uniform":
                noise = np.random.uniform(
                        low=mean_in_sec-range_in_sec, high=mean_in_sec+range_in_sec, size=rec_type.shape[0]
                    )
            elif shape == "gaussian":
                noise = np.random.normal(
                    loc=mean_in_sec, scale=range_in_sec, size=rec_type.shape[0]
                )
            rec_type["tt"] += noise

    def add_noise_to_source(self, lat_pert=0.1, lon_pert=0.1, depth_pert=10, tau_pert=0.5):
        """Add random noise on source location

        :param lat_pert: Maximum perturbation on latitude in degree, defaults to 0.1
        :type lat_pert: float, optional
        :param lon_pert: Maximum perturbation on longitude in degree, defaults to 0.1
        :type lon_pert: float, optional
        :param depth_pert: Maximum perturbation on depth in km, defaults to 10
        :type depth_pert: float, optional
        :param tau_pert: Maximum perturbation on origin time in sec, defaults to 0.0
        :type tau_pert: float, optional
        """
        self.log.SrcReclog.info("Adding noise on source location...")
        self.src_points["evla"] += np.random.uniform(-lat_pert, lat_pert, self.src_points.shape[0])
        self.src_points["evlo"] += np.random.uniform(-lon_pert, lon_pert, self.src_points.shape[0])
        self.src_points["evdp"] += np.random.uniform(-depth_pert, depth_pert, self.src_points.shape[0])
        self.src_points["origin_time"] +=  pd.to_timedelta(np.random.uniform(-tau_pert, tau_pert, self.src_points.shape[0]))

    def rotate(self, clat:float, clon:float, angle:float, reverse=False):
        """Rotate sources and receivers around a center point

        :param clat: Latitude of the center
        :type clat: float
        :param clon: Longitude of the center
        :type clon: float
        :param angle: anti-clockwise angle in degree
        :type angle: float
        """
        from .utils.rotate import rtp_rotation, rtp_rotation_reverse

        rotation_func = rtp_rotation_reverse if reverse else rtp_rotation

        self.sources["evla"], self.sources["evlo"] = rotation_func(
            self.sources["evla"].to_numpy(), self.sources["evlo"].to_numpy(), clat, clon, angle
        )

        self.receivers["stla"], self.receivers["stlo"] = rotation_func(
            self.receivers["stla"].to_numpy(), self.receivers["stlo"].to_numpy(), clat, clon, angle
        )

        update_position(self)

    def to_utm(self, zone):
        """Convert sources and receivers to UTM coordinates

        :param zone: UTM zone number
        :type zone: int
        """
        from pyproj import Proj

        latlon2utm = Proj(proj="utm", zone=zone, ellps="WGS84")

        self.sources["evlo"], self.sources["evla"] = latlon2utm(
            self.sources["evlo"], self.sources["evla"]
        )
        self.receivers["stlo"], self.receivers["stla"] = latlon2utm(
            self.receivers["stlo"], self.receivers["stla"]
        )

        update_position(self)
        
    def write_receivers(self, fname: str):
        """
        Write receivers to a txt file.

        :param fname: Path to output txt file of receivers
        """
        receivers = self.receivers.copy()
        if "weight" in receivers:
            receivers["weight"] = receivers["weight"].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )
        receivers.to_csv(fname, sep=" ", header=False, index=False)

    def write_sources(self, fname: str):
        """
        Write sources to a txt file.

        :param fname: Path to output txt file of sources
        """
        sources = self.sources.copy()
        if "weight" in sources:
            sources["weight"] = sources["weight"].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )
        sources.to_csv(fname, sep=" ", header=False, index=False)

    @classmethod
    def from_seispy(cls, rf_path: str):
        """Read and convert source and station information from
        receiver function data calculated by Seispy

        :param rf_path: Path to receiver functions calculated by Seispy
        :type rf_path: str
        :return: New instance of class SrcRec
        :rtype: SrcRec
        """
        from .io.seispy import Seispy

        sr = cls("")
        # Initial an instance of Seispy
        seispyio = Seispy(rf_path)

        # Load station info from SAC header
        seispyio._load_sta_info()

        # Read finallist.dat
        seispyio.get_rf_info()

        # Convert to SrcRec format
        sr.src_points, sr.rec_points = seispyio.to_src_rec_points()

        # update number of receivers
        sr.update_num_rec()

        return sr

    # implemented in utils/vis.py
    def plot(self, color_by="depth", fname=None, **kwargs):
        """Plot sources and receivers with source-depth sections.

        :param color_by: Source attribute used for color mapping; either
                         ``"depth"`` or ``"weight"``, defaults to ``"depth"``
        :type color_by: str, optional
        :param fname: Path to output file, defaults to None
        :type fname: str, optional
        :param kwargs: Additional keyword arguments passed to Matplotlib's
                       ``Axes.scatter`` for source points, such as ``cmap``,
                       ``s``, ``alpha``, ``marker``, ``vmin`` and ``vmax``
        :return: matplotlib figure
        :rtype: matplotlib.figure.Figure
        """
        from .utils.vis import plot_src_rec

        return plot_src_rec(
            self, color_by=color_by, fname=fname, **kwargs
        )

    def plot_travel_time(
        self,
        color=None,
        fname=None,
        fig=None,
        ylim="adaptive",
        distance="dist_3d_km",
        **kwargs,
    ):
        """Plot absolute travel time against source--receiver distance.

        If the selected distance field is unavailable, epicentral distance is
        calculated before plotting.
        The returned Matplotlib figure remains editable; use
        ``figure.axes[0]`` to add lines, annotations, or other content.

        :param distance: Distance field used for the x-axis. Choose
                         ``"dist_3d_km"`` for three-dimensional distance,
                         ``"dist_deg"`` for epicentral distance in degrees,
                         or ``"dist_km"`` for epicentral distance in km,
                         defaults to ``"dist_3d_km"``.
        :type distance: str, optional
        :param color: Matplotlib-compatible point color. When ``None``, the
                      next color from the current axis color cycle is used.
        :param fname: Path to output file, defaults to None.
        :type fname: str, optional
        :param fig: Existing Matplotlib figure on which to draw, defaults to
                    None. Its current axis is used, or one is created when
                    necessary.
        :type fig: matplotlib.figure.Figure, optional
        :param ylim: Y-axis scaling strategy. Use ``"adaptive"`` to derive
                     limits from travel times at the minimum and maximum
                     epicentral distances, ``"auto"`` for Matplotlib
                     autoscaling, ``"inherit"`` to preserve the limits of an
                     existing figure, or pass ``(min, max)`` explicitly.
        :param kwargs: Additional keyword arguments passed to Matplotlib's
                       ``Axes.scatter``.
        :return: Matplotlib figure.
        :rtype: matplotlib.figure.Figure
        """
        if distance not in {"dist_deg", "dist_km", "dist_3d_km"}:
            raise ValueError(
                "distance must be 'dist_deg', 'dist_km', or 'dist_3d_km'"
            )

        if distance not in self.rec_points:
            self.log.SrcReclog.info("Calculating source--receiver distance...")
            self.calc_distaz()

        from .utils.vis import plot_travel_time

        return plot_travel_time(
            self,
            distance=distance,
            color=color,
            fname=fname,
            fig=fig,
            ylim=ylim,
            **kwargs,
        )


if __name__ == "__main__":
    sr = SrcRec.read("src_rec_file_checker_data_test1.dat_noised_evweighted")
    sr.write()
    print(sr.rec_points)
