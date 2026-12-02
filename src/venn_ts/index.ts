import {EventChoiceTable} from "./event_choice_table"
import {EventTypeTable} from "./event_type_table"
import {EventGutter} from "./event_gutter"
import {VennTimeSeriesRenderer} from "./vennrender"

import {ChannelSelector} from "./channel_selector"

import {register_models} from "@bokehjs/base"
import {ChannelAxis} from "./channel_axis"
import {DomainMarkers} from "./domain_axis"
import {PaletteSelector} from "./palettes"
register_models({
    EventChoiceTable,
    EventGutter,
    EventTypeTable,
    PaletteSelector,
    VennTimeSeriesRenderer,
    ChannelAxis,
    ChannelSelector,
    DomainMarkers,
})
