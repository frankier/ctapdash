import {DataTable, DataTableView} from "@bokehjs/models/widgets/tables/data_table"
import type * as p from "@bokehjs/core/properties"
import {EventGutter} from "./event_gutter"

class EventChoiceTableView extends DataTableView {
    declare model: EventChoiceTable

    override render(): void {
        super.render()
        this.wrapper_el.onpointermove = (event) => {
            const cell = this.grid.getCellFromEvent(event)
            const extent = cell == null ? [] : (this.data.getField(cell.row, "bounds") as number[])
            this.model.gutter.setv({preview: extent}, {sync: false})
        }
        this.wrapper_el.onpointerleave = () => this.clearPreview()
    }

    private clearPreview(): void {
        this.model.gutter.setv({preview: []}, {sync: false})
    }

    override remove(): void {
        this.clearPreview()
        super.remove()
    }
}

export namespace EventChoiceTable {
    export type Props = DataTable.Props & {gutter: p.Property<EventGutter>}
    export type Attrs = p.AttrsOf<Props>
}
export interface EventChoiceTable extends EventChoiceTable.Attrs {}
export class EventChoiceTable extends DataTable {
    static __module__ = "venn_ts.event_controls"
    declare properties: EventChoiceTable.Props
    static {
        this.prototype.default_view = EventChoiceTableView
        this.define<EventChoiceTable.Props>(({Ref}) => ({gutter: [Ref(EventGutter)]}))
    }
}
